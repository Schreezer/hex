//! Profile-guarded, single-threaded volume and L/R stereo balance controller
//! across A2DP (`'tacl'`) and 48 kHz Stereo HFP (`'tsco'`) handoffs.
//!
//! All CoreAudio listener callbacks, timed reassertions, rebalance checks,
//! entry snapshots, and release fades run serially on one worker thread.
//! Hardware volume writes run through [`OutputSuppressionCoordinator`] so
//! checking Hex's Mute/Duck state and writing volume are atomic per device.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{self, RecvTimeoutError, Sender, SyncSender};
use std::thread;
use std::time::{Duration, Instant};

use super::{
    BluetoothAudioHardware, BluetoothAudioProfile, CURRENT_AUDIO_PROFILE, ELEMENT_MAIN,
    ELEMENT_WILDCARD, ListenerToken, OutputSuppressionCoordinator, PropertyAddress, SCOPE_GLOBAL,
    SCOPE_OUTPUT, VIRTUAL_MAIN_VOLUME, VOLUME_SCALAR,
};

#[derive(Clone, Debug)]
pub(crate) struct StereoHfpTransitionConfig {
    pub(crate) fade_out_duration: Duration,
    pub(crate) fade_out_steps: usize,
    pub(crate) fade_out_max_duration: Duration,
    pub(crate) post_fade_out_settle: Duration,
    pub(crate) entry_settle_delay: Duration,
    pub(crate) volume_sync_interval: Duration,
    pub(crate) volume_sync_timeout: Duration,
    pub(crate) rebalance_check_delays: Vec<Duration>,
    pub(crate) idle_entry_reassert_delays: Vec<Duration>,
    pub(crate) idle_entry_spike_window: Duration,
    pub(crate) stale_sco_volume_ceiling: f32,
}

impl Default for StereoHfpTransitionConfig {
    fn default() -> Self {
        Self {
            fade_out_duration: Duration::from_millis(60),
            fade_out_steps: 4,
            fade_out_max_duration: Duration::from_millis(120),
            post_fade_out_settle: Duration::from_millis(15),
            entry_settle_delay: Duration::from_millis(850),
            volume_sync_interval: Duration::from_millis(150),
            volume_sync_timeout: Duration::from_secs(2),
            rebalance_check_delays: vec![
                Duration::from_millis(150),
                Duration::from_millis(450),
                Duration::from_millis(900),
            ],
            idle_entry_reassert_delays: vec![
                Duration::from_millis(250),
                Duration::from_millis(600),
                Duration::from_millis(950),
            ],
            idle_entry_spike_window: Duration::from_millis(400),
            stale_sco_volume_ceiling: 0.06,
        }
    }
}

/// Snapshot captured before `btfo = 0`, handed to `complete_release` or
/// `restore_after_failed_release`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StereoHfpReleasePlan {
    generation: u64,
    manual_hfp_volume: Option<f32>,
    pre_fade_sco_volume: Option<f32>,
    pre_fade_sco_channels: Option<(f32, f32)>,
    is_alive: bool,
}

/// Profile-guarded output volume and L/R balance helper:
/// 1. Main channel (`'volm'` element 0) when directly settable
/// 2. Explicit left (ch 1) + right (ch 2) with `'avcp'` guard and rollback so L == R
/// 3. VirtualMainVolume (`'vmvc'`) fallback
pub(crate) struct SystemAudioVolume;

impl SystemAudioVolume {
    pub(crate) fn set_output_volume(
        hardware: &dyn BluetoothAudioHardware,
        device_id: u32,
        volume: f32,
        expected_profile: Option<u32>,
    ) -> bool {
        if device_id == 0 {
            return false;
        }
        let clamped = volume.clamp(0.0, 1.0);
        let profile_matches = || {
            expected_profile.is_none_or(|p| hardware.current_audio_profile(device_id) == Some(p))
        };

        if hardware.has_settable_volume(device_id, ELEMENT_MAIN) {
            if !profile_matches() {
                return false;
            }
            return hardware.set_channel_volume(device_id, ELEMENT_MAIN, clamped) == 0;
        }

        let left_settable = hardware.has_settable_volume(device_id, 1);
        let right_settable = hardware.has_settable_volume(device_id, 2);
        if left_settable && right_settable {
            let Some(prior_left) = hardware.get_channel_volume(device_id, 1) else {
                return false;
            };
            if hardware.get_channel_volume(device_id, 2).is_none() {
                return false;
            }
            if !profile_matches() || hardware.set_channel_volume(device_id, 1, clamped) != 0 {
                return false;
            }
            let right_ok =
                profile_matches() && hardware.set_channel_volume(device_id, 2, clamped) == 0;
            if !right_ok {
                if profile_matches() {
                    let _ = hardware.set_channel_volume(device_id, 1, prior_left);
                }
                return false;
            }
            return true;
        }

        if !profile_matches() {
            return false;
        }
        hardware.set_virtual_main_volume(device_id, clamped) == 0
    }

    /// Writes independent left and right channel levels when the user had an
    /// intentional non-centered L/R balance, falling back to `set_output_volume`
    /// if per-channel controls are unavailable.
    pub(crate) fn set_channel_pair(
        hardware: &dyn BluetoothAudioHardware,
        device_id: u32,
        left: f32,
        right: f32,
        expected_profile: Option<u32>,
    ) -> bool {
        if device_id == 0 {
            return false;
        }
        let left = left.clamp(0.0, 1.0);
        let right = right.clamp(0.0, 1.0);
        if (left - right).abs() <= 0.005 {
            return Self::set_output_volume(hardware, device_id, left, expected_profile);
        }
        let profile_matches = || {
            expected_profile.is_none_or(|p| hardware.current_audio_profile(device_id) == Some(p))
        };
        if hardware.has_settable_volume(device_id, 1) && hardware.has_settable_volume(device_id, 2)
        {
            let Some(prior_left) = hardware.get_channel_volume(device_id, 1) else {
                return false;
            };
            if hardware.get_channel_volume(device_id, 2).is_none() {
                return false;
            }
            if !profile_matches() || hardware.set_channel_volume(device_id, 1, left) != 0 {
                return false;
            }
            let right_ok =
                profile_matches() && hardware.set_channel_volume(device_id, 2, right) == 0;
            if !right_ok {
                if profile_matches() {
                    let _ = hardware.set_channel_volume(device_id, 1, prior_left);
                }
                return false;
            }
            return true;
        }
        Self::set_output_volume(hardware, device_id, (left + right) * 0.5, expected_profile)
    }

    pub(crate) fn rebalance_if_drifted(
        hardware: &dyn BluetoothAudioHardware,
        device_id: u32,
        expected_profile: Option<u32>,
        preferred_volume: Option<f32>,
    ) -> bool {
        if device_id == 0 || !hardware.is_alive(device_id) {
            return false;
        }
        if let Some(expected) = expected_profile
            && hardware.current_audio_profile(device_id) != Some(expected)
        {
            return false;
        }
        let (Some(left), Some(right)) = (
            hardware.get_channel_volume(device_id, 1),
            hardware.get_channel_volume(device_id, 2),
        ) else {
            return false;
        };
        if (left - right).abs() <= 0.005 {
            return false;
        }
        let target = preferred_volume
            .unwrap_or_else(|| left.max(right))
            .clamp(0.0, 1.0);
        tracing::debug!(
            device_id,
            left,
            right,
            target,
            "StereoHFP: re-centering L/R balance drift"
        );
        Self::set_output_volume(hardware, device_id, target, expected_profile)
    }

    pub(crate) fn is_balance_centered(
        hardware: &dyn BluetoothAudioHardware,
        device_id: u32,
    ) -> bool {
        let (Some(left), Some(right)) = (
            hardware.get_channel_volume(device_id, 1),
            hardware.get_channel_volume(device_id, 2),
        ) else {
            return true;
        };
        (left - right).abs() <= 0.015
    }
}

struct IdleEntryRestore {
    target: f32,
    target_channels: Option<(f32, f32)>,
    started_at: Instant,
    applied_at: Option<Instant>,
    stale_levels: Vec<f32>,
    user_took_over: bool,
}

#[derive(Default)]
struct DeviceVolumeState {
    generation: u64,
    saved_a2dp_volume: Option<f32>,
    saved_a2dp_channels: Option<(f32, f32)>,
    settled_sco_level: Option<f32>,
    sync_volume_to_a2dp: bool,
    is_faded_out: bool,
    user_balance_was_centered: bool,
    idle_restore: Option<IdleEntryRestore>,
    entry_listeners: Vec<ListenerToken>,
}

enum ScheduledAction {
    IdleReassert {
        output_id: u32,
        expected_gen: u64,
        finish: bool,
    },
    SettledCapture {
        output_id: u32,
        expected_gen: u64,
    },
    Rebalance {
        output_id: u32,
        expected_profile: u32,
        preferred_volume: Option<f32>,
        expected_gen: u64,
    },
    SyncA2dp {
        output_id: u32,
        target_volume: f32,
        target_channels: Option<(f32, f32)>,
        only_if_faded_zero: bool,
        expected_gen: u64,
        started_at: Instant,
    },
}

struct ScheduledEvent {
    at: Instant,
    action: ScheduledAction,
}

enum VolumeCommand {
    PrepareForEntry {
        output_id: u32,
        /// Whether the live level may replace the saved A2DP level. A stale
        /// SCO recovery keeps the saved level because the live value can
        /// still be the raised SCO level macOS applied.
        resnapshot: bool,
        reply: SyncSender<()>,
    },
    ApplySavedVolumeForIdleEntry {
        output_id: u32,
        reply: SyncSender<()>,
    },
    HardwareChanged {
        output_id: u32,
        expected_gen: u64,
    },
    FadeOutForRelease {
        output_id: u32,
        skip_fade: bool,
        reply: SyncSender<StereoHfpReleasePlan>,
    },
    RestoreAfterFailedRelease {
        output_id: u32,
        plan: StereoHfpReleasePlan,
        reply: SyncSender<()>,
    },
    CompleteRelease {
        output_id: u32,
        plan: StereoHfpReleasePlan,
    },
    Reset {
        output_id: u32,
    },
}

pub(crate) struct StereoHfpVolumeController {
    sender: Sender<VolumeCommand>,
}

impl StereoHfpVolumeController {
    pub(crate) fn new(
        hardware: Arc<dyn BluetoothAudioHardware>,
        config: StereoHfpTransitionConfig,
        suppression: Arc<dyn OutputSuppressionCoordinator>,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        let worker_sender = sender.clone();
        let _ = thread::Builder::new()
            .name("stereo-hfp-volume".into())
            .spawn(move || {
                let mut worker = VolumeWorker {
                    hardware,
                    config,
                    suppression,
                    sender: worker_sender,
                    devices: HashMap::new(),
                    scheduled: Vec::new(),
                };
                worker.run(receiver);
            });
        Self { sender }
    }

    pub(crate) fn prepare_for_entry(&self, output_id: u32, resnapshot: bool) {
        if output_id == 0 {
            return;
        }
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .sender
            .send(VolumeCommand::PrepareForEntry {
                output_id,
                resnapshot,
                reply,
            })
            .is_ok()
        {
            let _ = rx.recv();
        }
    }

    pub(crate) fn apply_saved_volume_for_idle_entry(&self, output_id: u32) {
        if output_id == 0 {
            return;
        }
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .sender
            .send(VolumeCommand::ApplySavedVolumeForIdleEntry { output_id, reply })
            .is_ok()
        {
            let _ = rx.recv();
        }
    }

    pub(crate) fn fade_out_for_release(
        &self,
        output_id: u32,
        skip_fade: bool,
    ) -> StereoHfpReleasePlan {
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .sender
            .send(VolumeCommand::FadeOutForRelease {
                output_id,
                skip_fade,
                reply,
            })
            .is_err()
        {
            return StereoHfpReleasePlan {
                generation: 0,
                manual_hfp_volume: None,
                pre_fade_sco_volume: None,
                pre_fade_sco_channels: None,
                is_alive: false,
            };
        }
        rx.recv().unwrap_or(StereoHfpReleasePlan {
            generation: 0,
            manual_hfp_volume: None,
            pre_fade_sco_volume: None,
            pre_fade_sco_channels: None,
            is_alive: false,
        })
    }

    pub(crate) fn restore_after_failed_release(&self, output_id: u32, plan: StereoHfpReleasePlan) {
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .sender
            .send(VolumeCommand::RestoreAfterFailedRelease {
                output_id,
                plan,
                reply,
            })
            .is_ok()
        {
            let _ = rx.recv();
        }
    }

    pub(crate) fn complete_release(&self, output_id: u32, plan: StereoHfpReleasePlan) {
        let _ = self
            .sender
            .send(VolumeCommand::CompleteRelease { output_id, plan });
    }

    pub(crate) fn reset(&self, output_id: u32) {
        let _ = self.sender.send(VolumeCommand::Reset { output_id });
    }
}

struct VolumeWorker {
    hardware: Arc<dyn BluetoothAudioHardware>,
    config: StereoHfpTransitionConfig,
    suppression: Arc<dyn OutputSuppressionCoordinator>,
    sender: Sender<VolumeCommand>,
    devices: HashMap<u32, DeviceVolumeState>,
    scheduled: Vec<ScheduledEvent>,
}

impl VolumeWorker {
    fn run(&mut self, receiver: mpsc::Receiver<VolumeCommand>) {
        loop {
            self.fire_due_events();
            let next_deadline = self.scheduled.iter().map(|e| e.at).min();
            let command = match next_deadline {
                Some(deadline) => {
                    let wait = deadline.saturating_duration_since(Instant::now());
                    match receiver.recv_timeout(wait) {
                        Ok(cmd) => Some(cmd),
                        Err(RecvTimeoutError::Timeout) => None,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
                None => match receiver.recv() {
                    Ok(cmd) => Some(cmd),
                    Err(_) => break,
                },
            };
            if let Some(cmd) = command {
                self.handle(cmd);
            }
        }
    }

    fn write_volume_guarded(&self, output_id: u32, volume: f32, expected_profile: u32) -> bool {
        let hw = self.hardware.as_ref();
        self.suppression.with_unsuppressed(output_id, &mut || {
            SystemAudioVolume::set_output_volume(hw, output_id, volume, Some(expected_profile))
        })
    }

    fn write_channels_guarded(
        &self,
        output_id: u32,
        left: f32,
        right: f32,
        expected_profile: u32,
    ) -> bool {
        let hw = self.hardware.as_ref();
        self.suppression.with_unsuppressed(output_id, &mut || {
            SystemAudioVolume::set_channel_pair(hw, output_id, left, right, Some(expected_profile))
        })
    }

    fn rebalance_guarded(
        &self,
        output_id: u32,
        expected_profile: u32,
        preferred_volume: Option<f32>,
    ) -> bool {
        let hw = self.hardware.as_ref();
        self.suppression.with_unsuppressed(output_id, &mut || {
            SystemAudioVolume::rebalance_if_drifted(
                hw,
                output_id,
                Some(expected_profile),
                preferred_volume,
            )
        })
    }

    fn handle(&mut self, command: VolumeCommand) {
        match command {
            VolumeCommand::PrepareForEntry {
                output_id,
                resnapshot,
                reply,
            } => {
                self.prepare_for_entry(output_id, resnapshot);
                let _ = reply.send(());
            }
            VolumeCommand::ApplySavedVolumeForIdleEntry { output_id, reply } => {
                if let Some(gen_id) = self.devices.get(&output_id).map(|d| d.generation) {
                    self.handle_idle_restore_event(output_id, gen_id);
                }
                let _ = reply.send(());
            }
            VolumeCommand::HardwareChanged {
                output_id,
                expected_gen,
            } => {
                self.handle_idle_restore_event(output_id, expected_gen);
            }
            VolumeCommand::FadeOutForRelease {
                output_id,
                skip_fade,
                reply,
            } => {
                let plan = self.fade_out_for_release(output_id, skip_fade);
                let _ = reply.send(plan);
            }
            VolumeCommand::RestoreAfterFailedRelease {
                output_id,
                plan,
                reply,
            } => {
                self.restore_after_failed_release(output_id, plan);
                let _ = reply.send(());
            }
            VolumeCommand::CompleteRelease { output_id, plan } => {
                self.complete_release(output_id, plan);
            }
            VolumeCommand::Reset { output_id } => {
                self.cancel_scheduled_for(output_id);
                self.devices.remove(&output_id);
            }
        }
    }

    fn fire_due_events(&mut self) {
        let now = Instant::now();
        let mut due = Vec::new();
        let mut remaining = Vec::with_capacity(self.scheduled.len());
        for event in self.scheduled.drain(..) {
            if event.at <= now {
                due.push(event);
            } else {
                remaining.push(event);
            }
        }
        self.scheduled = remaining;
        due.sort_by_key(|e| e.at);
        for event in due {
            match event.action {
                ScheduledAction::IdleReassert {
                    output_id,
                    expected_gen,
                    finish,
                } => {
                    self.handle_idle_restore_event(output_id, expected_gen);
                    if finish {
                        self.finish_idle_entry_restore(output_id, expected_gen);
                    }
                }
                ScheduledAction::SettledCapture {
                    output_id,
                    expected_gen,
                } => {
                    let is_sco = self.hardware.current_audio_profile(output_id)
                        == Some(BluetoothAudioProfile::Sco.raw());
                    let level = is_sco.then(|| self.read_stable_volume(output_id)).flatten();
                    if let Some(dev) = self.devices.get_mut(&output_id)
                        && dev.generation == expected_gen
                        && is_sco
                        && !self.suppression.is_suppressed(output_id)
                    {
                        dev.settled_sco_level = level;
                    }
                }
                ScheduledAction::Rebalance {
                    output_id,
                    expected_profile,
                    preferred_volume,
                    expected_gen,
                } => {
                    let valid = self.devices.get(&output_id).is_some_and(|d| {
                        d.generation == expected_gen && d.user_balance_was_centered
                    });
                    if valid {
                        self.rebalance_guarded(output_id, expected_profile, preferred_volume);
                    }
                }
                ScheduledAction::SyncA2dp {
                    output_id,
                    target_volume,
                    target_channels,
                    only_if_faded_zero,
                    expected_gen,
                    started_at,
                } => {
                    self.step_a2dp_volume_sync(
                        output_id,
                        target_volume,
                        target_channels,
                        only_if_faded_zero,
                        expected_gen,
                        started_at,
                    );
                }
            }
        }
    }

    fn cancel_scheduled_for(&mut self, output_id: u32) {
        self.scheduled.retain(|e| match e.action {
            ScheduledAction::IdleReassert { output_id: id, .. }
            | ScheduledAction::SettledCapture { output_id: id, .. }
            | ScheduledAction::Rebalance { output_id: id, .. }
            | ScheduledAction::SyncA2dp { output_id: id, .. } => id != output_id,
        });
    }

    fn prepare_for_entry(&mut self, output_id: u32, resnapshot: bool) {
        self.cancel_scheduled_for(output_id);
        let current_profile = self.hardware.current_audio_profile(output_id);
        let current_centered =
            SystemAudioVolume::is_balance_centered(self.hardware.as_ref(), output_id);
        let live_vol = self.read_stable_volume(output_id);
        let live_channels = self
            .hardware
            .get_channel_volume(output_id, 1)
            .zip(self.hardware.get_channel_volume(output_id, 2))
            .map(|(l, r)| (l.clamp(0.0, 1.0), r.clamp(0.0, 1.0)));
        let suppressed = self.suppression.is_suppressed(output_id);

        let dev = self.devices.entry(output_id).or_default();
        dev.generation = dev.generation.wrapping_add(1);
        let gen_id = dev.generation;
        dev.entry_listeners.clear();
        dev.idle_restore = None;
        dev.settled_sco_level = None;
        dev.sync_volume_to_a2dp = false;

        if !dev.is_faded_out {
            dev.user_balance_was_centered = current_centered;
        }
        // Snapshot the headset's actual A2DP level (including 0.0 / muted and
        // any intentional L/R channel balance) whenever Hex is not currently
        // fading or suppressing output. A recovery that just forced A2DP keeps
        // the level saved before the profile left A2DP: the live read can
        // still be the raised SCO level macOS applied before it restores.
        if !suppressed
            && !dev.is_faded_out
            && ((resnapshot && current_profile == Some(BluetoothAudioProfile::A2dp.raw()))
                || dev.saved_a2dp_volume.is_none())
            && let Some(vol) = live_vol
        {
            dev.saved_a2dp_volume = Some(vol.clamp(0.0, 1.0));
            dev.saved_a2dp_channels = (!dev.user_balance_was_centered)
                .then_some(live_channels)
                .flatten();
        }
        dev.is_faded_out = false;

        let Some(target) = dev.saved_a2dp_volume else {
            self.scheduled.push(ScheduledEvent {
                at: Instant::now() + self.config.entry_settle_delay,
                action: ScheduledAction::SettledCapture {
                    output_id,
                    expected_gen: gen_id,
                },
            });
            self.schedule_rebalance_checks(
                output_id,
                BluetoothAudioProfile::Sco.raw(),
                None,
                gen_id,
            );
            return;
        };

        dev.idle_restore = Some(IdleEntryRestore {
            target,
            target_channels: dev.saved_a2dp_channels,
            started_at: Instant::now(),
            applied_at: None,
            stale_levels: Vec::new(),
            user_took_over: false,
        });
        self.install_volume_listeners(output_id, gen_id);

        let now = Instant::now();
        let mut delays = self.config.idle_entry_reassert_delays.clone();
        delays.sort();
        if delays.is_empty() {
            self.scheduled.push(ScheduledEvent {
                at: now + self.config.entry_settle_delay,
                action: ScheduledAction::IdleReassert {
                    output_id,
                    expected_gen: gen_id,
                    finish: true,
                },
            });
        } else {
            let last_idx = delays.len() - 1;
            for (idx, delay) in delays.into_iter().enumerate() {
                self.scheduled.push(ScheduledEvent {
                    at: now + delay,
                    action: ScheduledAction::IdleReassert {
                        output_id,
                        expected_gen: gen_id,
                        finish: idx == last_idx,
                    },
                });
            }
        }
    }

    fn install_volume_listeners(&mut self, output_id: u32, expected_gen: u64) {
        let addresses = [
            PropertyAddress {
                selector: CURRENT_AUDIO_PROFILE,
                scope: SCOPE_GLOBAL,
                element: ELEMENT_MAIN,
            },
            PropertyAddress {
                selector: VIRTUAL_MAIN_VOLUME,
                scope: SCOPE_OUTPUT,
                element: ELEMENT_MAIN,
            },
            PropertyAddress {
                selector: VOLUME_SCALAR,
                scope: SCOPE_OUTPUT,
                element: ELEMENT_WILDCARD,
            },
        ];
        let mut tokens = Vec::with_capacity(addresses.len());
        for addr in addresses {
            let tx = self.sender.clone();
            if let Some(token) = self.hardware.add_property_listener(
                output_id,
                addr,
                Arc::new(move || {
                    let _ = tx.send(VolumeCommand::HardwareChanged {
                        output_id,
                        expected_gen,
                    });
                }),
            ) {
                tokens.push(token);
            }
        }
        if let Some(dev) = self.devices.get_mut(&output_id)
            && dev.generation == expected_gen
        {
            dev.entry_listeners = tokens;
        }
    }

    fn handle_idle_restore_event(&mut self, output_id: u32, expected_gen: u64) {
        if !self.hardware.is_alive(output_id)
            || self.hardware.current_audio_profile(output_id)
                != Some(BluetoothAudioProfile::Sco.raw())
        {
            return;
        }
        if self.suppression.is_suppressed(output_id) {
            if let Some(dev) = self.devices.get_mut(&output_id)
                && dev.generation == expected_gen
                && let Some(restore) = dev.idle_restore.as_mut()
            {
                restore.user_took_over = true;
            }
            return;
        }

        let levels = self.read_channel_levels(output_id);
        let left_right = self
            .hardware
            .get_channel_volume(output_id, 1)
            .zip(self.hardware.get_channel_volume(output_id, 2));
        let tolerance = 0.01_f32;
        let write_target = {
            let Some(dev) = self.devices.get_mut(&output_id) else {
                return;
            };
            if dev.generation != expected_gen {
                return;
            }
            let Some(restore) = dev.idle_restore.as_mut() else {
                return;
            };
            if restore.user_took_over {
                return;
            }
            let target = restore.target;
            let target_channels = restore.target_channels;
            let off_target: Vec<f32> =
                if let (Some((tl, tr)), Some((cl, cr))) = (target_channels, left_right) {
                    let mut diff = Vec::new();
                    if (cl - tl).abs() > tolerance {
                        diff.push(cl);
                    }
                    if (cr - tr).abs() > tolerance {
                        diff.push(cr);
                    }
                    diff
                } else {
                    levels
                        .into_iter()
                        .filter(|&level| (level - target).abs() > tolerance)
                        .collect()
                };
            let now = Instant::now();
            match restore.applied_at {
                None => {
                    restore.applied_at = Some(now);
                    restore.stale_levels = off_target.clone();
                    (!off_target.is_empty()).then_some((target, target_channels))
                }
                Some(applied_at) => {
                    if off_target.is_empty() {
                        None
                    } else {
                        let in_spike_window = now.saturating_duration_since(applied_at)
                            <= self.config.idle_entry_spike_window;
                        let is_bluetoothd_push = off_target.iter().all(|&level| {
                            level <= self.config.stale_sco_volume_ceiling
                                || restore
                                    .stale_levels
                                    .iter()
                                    .any(|&stale| (stale - level).abs() <= tolerance)
                        });
                        if in_spike_window || is_bluetoothd_push {
                            if in_spike_window {
                                restore.stale_levels.extend(off_target);
                            }
                            Some((target, target_channels))
                        } else {
                            restore.user_took_over = true;
                            None
                        }
                    }
                }
            }
        };

        if let Some((target, target_channels)) = write_target {
            // Atomically checks suppression and writes volume under the
            // per-output suppression lock so a concurrent Mute/Duck wins.
            let wrote = match target_channels {
                Some((left, right)) => self.write_channels_guarded(
                    output_id,
                    left,
                    right,
                    BluetoothAudioProfile::Sco.raw(),
                ),
                None => {
                    self.write_volume_guarded(output_id, target, BluetoothAudioProfile::Sco.raw())
                }
            };
            if !wrote
                && self.suppression.is_suppressed(output_id)
                && let Some(dev) = self.devices.get_mut(&output_id)
                && dev.generation == expected_gen
                && let Some(restore) = dev.idle_restore.as_mut()
            {
                restore.user_took_over = true;
            }
        }
    }

    fn finish_idle_entry_restore(&mut self, output_id: u32, expected_gen: u64) {
        let should_wait_more = self.devices.get(&output_id).is_some_and(|dev| {
            dev.generation == expected_gen
                && dev.idle_restore.as_ref().is_some_and(|restore| {
                    !restore.user_took_over
                        && restore.started_at.elapsed() < self.config.volume_sync_timeout
                        && restore
                            .applied_at
                            .is_none_or(|at| at.elapsed() < self.config.idle_entry_spike_window)
                })
        });
        if should_wait_more {
            self.scheduled.push(ScheduledEvent {
                at: Instant::now() + self.config.volume_sync_interval,
                action: ScheduledAction::IdleReassert {
                    output_id,
                    expected_gen,
                    finish: true,
                },
            });
            return;
        }
        let is_sco = self.hardware.current_audio_profile(output_id)
            == Some(BluetoothAudioProfile::Sco.raw());
        let settled = is_sco.then(|| self.read_stable_volume(output_id)).flatten();
        let rebalance_target = {
            let Some(dev) = self.devices.get_mut(&output_id) else {
                return;
            };
            if dev.generation != expected_gen {
                return;
            }
            let restore = dev.idle_restore.take();
            dev.entry_listeners.clear();
            if is_sco {
                if !self.suppression.is_suppressed(output_id) {
                    dev.settled_sco_level = settled;
                }
                restore.and_then(|r| (!r.user_took_over).then_some(r.target))
            } else {
                None
            }
        };
        if let Some(target) = rebalance_target {
            self.schedule_rebalance_checks(
                output_id,
                BluetoothAudioProfile::Sco.raw(),
                Some(target),
                expected_gen,
            );
        }
    }

    fn fade_out_for_release(&mut self, output_id: u32, skip_fade: bool) -> StereoHfpReleasePlan {
        self.cancel_scheduled_for(output_id);
        let is_alive = self.hardware.is_alive(output_id);
        let is_in_sco = is_alive
            && self.hardware.current_audio_profile(output_id)
                == Some(BluetoothAudioProfile::Sco.raw());
        let is_playing = is_alive && self.hardware.is_running_somewhere(output_id);
        let current_vol = is_alive
            .then(|| self.read_stable_volume(output_id))
            .flatten();
        let current_channels = is_alive
            .then(|| {
                self.hardware
                    .get_channel_volume(output_id, 1)
                    .zip(self.hardware.get_channel_volume(output_id, 2))
                    .map(|(l, r)| (l.clamp(0.0, 1.0), r.clamp(0.0, 1.0)))
            })
            .flatten();
        let current_centered =
            is_alive && SystemAudioVolume::is_balance_centered(self.hardware.as_ref(), output_id);
        let suppressed = self.suppression.is_suppressed(output_id);

        let (gen_id, manual_hfp_volume, fade_start, pre_fade_sco_channels) = {
            let dev = self.devices.entry(output_id).or_default();
            dev.generation = dev.generation.wrapping_add(1);
            let gen_id = dev.generation;
            let was_clamped = dev
                .idle_restore
                .as_ref()
                .is_some_and(|restore| !restore.user_took_over);
            dev.idle_restore = None;
            dev.entry_listeners.clear();

            if !dev.is_faded_out && !was_clamped && !suppressed {
                dev.user_balance_was_centered = current_centered;
            }

            let mut manual_hfp_volume = None;
            if let Some(cur) = current_vol
                && is_in_sco
                && !dev.is_faded_out
                && !was_clamped
                && !suppressed
            {
                let reference = dev.settled_sco_level.or(dev.saved_a2dp_volume);
                if let Some(reference) = reference
                    && (cur - reference).abs() > 0.025
                {
                    manual_hfp_volume = Some(cur);
                    dev.sync_volume_to_a2dp = true;
                    dev.saved_a2dp_volume = Some(cur);
                    dev.saved_a2dp_channels = (!dev.user_balance_was_centered)
                        .then_some(current_channels)
                        .flatten();
                }
            }

            let fade_start = if !skip_fade
                && is_in_sco
                && is_playing
                && !was_clamped
                && !suppressed
                && let Some(start_vol) = current_vol.filter(|&v| v > 0.005)
            {
                dev.is_faded_out = true;
                Some(start_vol)
            } else {
                None
            };
            let pre_fade_channels = fade_start
                .and_then(|_| (!dev.user_balance_was_centered).then_some(current_channels))
                .flatten();
            (gen_id, manual_hfp_volume, fade_start, pre_fade_channels)
        };

        let pre_fade_sco_volume = if let Some(start_vol) = fade_start {
            let steps = self.config.fade_out_steps.max(1);
            let step_interval = self.config.fade_out_duration / steps as u32;
            let deadline = Instant::now() + self.config.fade_out_max_duration;
            for step in 1..=steps {
                if Instant::now() >= deadline {
                    self.write_volume_guarded(output_id, 0.0, BluetoothAudioProfile::Sco.raw());
                    break;
                }
                let frac = step as f32 / steps as f32;
                let eased = 0.5 * (1.0 - (frac * std::f32::consts::PI).cos());
                let level = (start_vol * (1.0 - eased)).max(0.0);
                if !self.write_volume_guarded(output_id, level, BluetoothAudioProfile::Sco.raw()) {
                    break;
                }
                if step < steps && !step_interval.is_zero() {
                    thread::sleep(step_interval);
                }
            }
            if !self.config.post_fade_out_settle.is_zero() {
                thread::sleep(self.config.post_fade_out_settle);
            }
            Some(start_vol)
        } else {
            None
        };

        StereoHfpReleasePlan {
            generation: gen_id,
            manual_hfp_volume,
            pre_fade_sco_volume,
            pre_fade_sco_channels,
            is_alive,
        }
    }

    fn restore_after_failed_release(&mut self, output_id: u32, plan: StereoHfpReleasePlan) {
        let should_restore = match self.devices.get_mut(&output_id) {
            Some(dev) if dev.generation == plan.generation => {
                dev.is_faded_out = false;
                dev.sync_volume_to_a2dp = false;
                plan.pre_fade_sco_volume
                    .map(|level| (level, plan.pre_fade_sco_channels))
            }
            _ => None,
        };
        if let Some((level, channels)) = should_restore
            && self.hardware.is_alive(output_id)
        {
            let wrote = match channels {
                Some((left, right)) => self.write_channels_guarded(
                    output_id,
                    left,
                    right,
                    BluetoothAudioProfile::Sco.raw(),
                ),
                None => {
                    self.write_volume_guarded(output_id, level, BluetoothAudioProfile::Sco.raw())
                }
            };
            if wrote
                && let Some(dev) = self.devices.get_mut(&output_id)
                && dev.generation == plan.generation
            {
                dev.settled_sco_level = Some(level);
            }
        }
    }

    fn complete_release(&mut self, output_id: u32, plan: StereoHfpReleasePlan) {
        let (sync_spec, fallback_target) = {
            let Some(dev) = self.devices.get_mut(&output_id) else {
                return;
            };
            if dev.generation != plan.generation {
                return;
            }
            let target_a2dp = plan.manual_hfp_volume.or(dev.saved_a2dp_volume);
            if let Some(vol) = plan.manual_hfp_volume
                && dev.sync_volume_to_a2dp
                && plan.is_alive
            {
                (Some((vol, None, false)), target_a2dp)
            } else if let Some(faded_from) = plan.pre_fade_sco_volume
                && plan.is_alive
            {
                // If our fade-to-zero survived the SCO->A2DP handoff, restore
                // the saved A2DP level (including any intentional L/R balance)
                // once A2DP returns so playback isn't left silent or flattened.
                let restore_target = target_a2dp.unwrap_or(faded_from);
                (
                    Some((restore_target, dev.saved_a2dp_channels, true)),
                    Some(restore_target),
                )
            } else {
                dev.settled_sco_level = None;
                dev.is_faded_out = false;
                (None, target_a2dp)
            }
        };

        if let Some((target_volume, target_channels, only_if_faded_zero)) = sync_spec {
            self.step_a2dp_volume_sync(
                output_id,
                target_volume,
                target_channels,
                only_if_faded_zero,
                plan.generation,
                Instant::now(),
            );
        } else if plan.is_alive {
            self.schedule_rebalance_checks(
                output_id,
                BluetoothAudioProfile::A2dp.raw(),
                fallback_target,
                plan.generation,
            );
        }
    }

    fn step_a2dp_volume_sync(
        &mut self,
        output_id: u32,
        target_volume: f32,
        target_channels: Option<(f32, f32)>,
        only_if_faded_zero: bool,
        expected_gen: u64,
        started_at: Instant,
    ) {
        let Some(dev) = self.devices.get(&output_id) else {
            return;
        };
        if dev.generation != expected_gen || !self.hardware.is_alive(output_id) {
            return;
        }
        if self.hardware.current_audio_profile(output_id) == Some(BluetoothAudioProfile::A2dp.raw())
        {
            let should_write = if only_if_faded_zero {
                target_volume > 0.005
                    && self
                        .read_stable_volume(output_id)
                        .is_some_and(|vol| vol <= 0.005)
            } else {
                true
            };
            if should_write {
                match target_channels {
                    Some((left, right)) => {
                        let _ = self.write_channels_guarded(
                            output_id,
                            left,
                            right,
                            BluetoothAudioProfile::A2dp.raw(),
                        );
                    }
                    None => {
                        let _ = self.write_volume_guarded(
                            output_id,
                            target_volume,
                            BluetoothAudioProfile::A2dp.raw(),
                        );
                    }
                }
            }
            if let Some(dev) = self.devices.get_mut(&output_id)
                && dev.generation == expected_gen
            {
                dev.sync_volume_to_a2dp = false;
                dev.settled_sco_level = None;
                dev.is_faded_out = false;
            }
            self.schedule_rebalance_checks(
                output_id,
                BluetoothAudioProfile::A2dp.raw(),
                Some(target_volume),
                expected_gen,
            );
            return;
        }
        if started_at.elapsed() >= self.config.volume_sync_timeout {
            if let Some(dev) = self.devices.get_mut(&output_id)
                && dev.generation == expected_gen
            {
                dev.sync_volume_to_a2dp = false;
                dev.is_faded_out = false;
            }
            return;
        }
        self.scheduled.push(ScheduledEvent {
            at: Instant::now() + self.config.volume_sync_interval,
            action: ScheduledAction::SyncA2dp {
                output_id,
                target_volume,
                target_channels,
                only_if_faded_zero,
                expected_gen,
                started_at,
            },
        });
    }

    fn schedule_rebalance_checks(
        &mut self,
        output_id: u32,
        expected_profile: u32,
        preferred_volume: Option<f32>,
        expected_gen: u64,
    ) {
        let centered = self
            .devices
            .get(&output_id)
            .is_some_and(|d| d.user_balance_was_centered);
        if !centered {
            return;
        }
        let now = Instant::now();
        for delay in &self.config.rebalance_check_delays {
            self.scheduled.push(ScheduledEvent {
                at: now + *delay,
                action: ScheduledAction::Rebalance {
                    output_id,
                    expected_profile,
                    preferred_volume,
                    expected_gen,
                },
            });
        }
    }

    fn read_stable_volume(&self, device_id: u32) -> Option<f32> {
        if let Some(v) = self.hardware.get_virtual_main_volume(device_id) {
            return Some(v);
        }
        let left = self.hardware.get_channel_volume(device_id, 1)?;
        let right = self.hardware.get_channel_volume(device_id, 2)?;
        Some((left + right) * 0.5)
    }

    fn read_channel_levels(&self, device_id: u32) -> Vec<f32> {
        [
            self.hardware.get_virtual_main_volume(device_id),
            self.hardware.get_channel_volume(device_id, 1),
            self.hardware.get_channel_volume(device_id, 2),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}
