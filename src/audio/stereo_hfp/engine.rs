//! Serial transition engine for `BTAudioHALPlugin` `btfo` handoffs.
//!
//! Runs every per-headset lease acquisition, `btfo` write, deferred retry,
//! and shutdown drain on one dedicated worker thread so:
//! - cancellation generations are scoped per `output_id` (dropping headset A
//!   never cancels headset B's engage);
//! - shutdown permanently rejects any new engages from detached opener threads
//!   and never fades playing audio to zero before `_exit`;
//! - release checks input IO idle *before* fading volume, rechecks after
//!   listener registration with a bounded fallback retry, and restores SCO
//!   volume on ignored `btfo = 0`;
//! - release waiters are registered off-worker with independent bounded
//!   deadlines so they fire immediately on release confirmation without ever
//!   stalling behind another headset's polling.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use super::volume::StereoHfpVolumeController;
use super::{
    BluetoothAudioHardware, BluetoothAudioProfile, DEVICE_IS_RUNNING_SOMEWHERE, ELEMENT_MAIN,
    FORMAT_A2DP, FORMAT_STEREO_HFP, ListenerToken, PropertyAddress, SCOPE_GLOBAL,
};

const BAD_DEVICE_ERROR: i32 = i32::from_be_bytes(*b"!dev");
const MAX_PENDING_RELEASE_RETRIES: usize = 3;

#[derive(Clone, Debug)]
pub(crate) struct HighStereoTimingConfig {
    pub(crate) input_idle_poll_interval: Duration,
    pub(crate) input_idle_timeout: Duration,
    pub(crate) post_input_idle_settle: Duration,
    pub(crate) a2dp_poll_interval: Duration,
    pub(crate) a2dp_wait_timeout: Duration,
    /// Bounded wait for macOS to reapply the A2DP level after a forced
    /// `btfo = 0` out of a stale SCO; a moved level is the user's current one.
    pub(crate) a2dp_volume_restore_poll_interval: Duration,
    pub(crate) a2dp_volume_restore_timeout: Duration,
    pub(crate) sco_poll_interval: Duration,
    pub(crate) sco_wait_timeout: Duration,
    pub(crate) post_sco_settle: Duration,
    pub(crate) deferred_release_retry_interval: Duration,
    /// Low-frequency input-only poll interval for unified input/output devices
    /// while another app holds the mic and playback keeps `IsRunningSomewhere` true.
    pub(crate) unified_input_poll_interval: Duration,
}

impl Default for HighStereoTimingConfig {
    fn default() -> Self {
        Self {
            input_idle_poll_interval: Duration::from_millis(20),
            input_idle_timeout: Duration::from_millis(300),
            post_input_idle_settle: Duration::from_millis(60),
            a2dp_poll_interval: Duration::from_millis(20),
            a2dp_wait_timeout: Duration::from_secs(1),
            a2dp_volume_restore_poll_interval: Duration::from_millis(20),
            a2dp_volume_restore_timeout: Duration::from_millis(500),
            sco_poll_interval: Duration::from_millis(25),
            sco_wait_timeout: Duration::from_millis(1500),
            post_sco_settle: Duration::from_millis(60),
            deferred_release_retry_interval: Duration::from_millis(250),
            unified_input_poll_interval: Duration::from_secs(1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum HighStereoEngageOutcome {
    /// `btfo = 1` reached `'tsco'` and a lease was acquired; `sample_rate` is
    /// the measured post-settle output rate.
    Engaged {
        sample_rate: f64,
    },
    /// Output is already in `'tsco'` and its input is busy (another app's mic
    /// session), or `btfo = 0` did not return a stale idle SCO to A2DP; the
    /// upgrade is skipped this open.
    WaitingForA2dp,
    /// `btfo = 1` never reached `'tsco'` within the timeout and was released.
    ScoTimeout,
    Failed(i32),
    /// Superseded for this headset or rejected during shutdown.
    Cancelled,
}

enum EngineCommand {
    Engage {
        output_id: u32,
        input_id: u32,
        generation: u64,
        reply: SyncSender<HighStereoEngageOutcome>,
    },
    ReleaseLease {
        output_id: u32,
        reason: &'static str,
        reply: Option<SyncSender<()>>,
    },
    RetryPendingRelease {
        output_id: u32,
    },
    #[cfg(test)]
    Forget {
        output_id: u32,
        reply: SyncSender<()>,
    },
    Shutdown {
        reply: SyncSender<()>,
    },
}

struct EngagedHeadset {
    input_id: u32,
    leases: usize,
    pending_release: bool,
    retry_attempts: usize,
    next_retry_at: Option<Instant>,
    retry_listener: Option<ListenerToken>,
}

type OnceCallback = Arc<Mutex<Option<Box<dyn FnOnce() + Send>>>>;

fn fire_once(cb: &OnceCallback) {
    let taken = cb.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(f) = taken {
        f();
    }
}

/// Coordinates release-completion waiters independently of the serial worker
/// queue so bounded deadlines fire on time even while the worker polls HAL.
struct ReleaseWaiterBook {
    active_outputs: HashSet<u32>,
    waiters: HashMap<u32, Vec<OnceCallback>>,
}

impl ReleaseWaiterBook {
    fn new() -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            active_outputs: HashSet::new(),
            waiters: HashMap::new(),
        }))
    }
}

struct GenerationMap {
    per_device: Mutex<HashMap<u32, u64>>,
    shutting_down: AtomicBool,
}

impl GenerationMap {
    fn new() -> Self {
        Self {
            per_device: Mutex::new(HashMap::new()),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn next_for(&self, output_id: u32) -> u64 {
        let mut map = self.per_device.lock().unwrap_or_else(|e| e.into_inner());
        let entry = map.entry(output_id).or_insert(0);
        *entry = entry.wrapping_add(1);
        *entry
    }

    fn is_current(&self, output_id: u32, generation: u64) -> bool {
        if self.shutting_down.load(Ordering::Acquire) {
            return false;
        }
        self.per_device
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&output_id)
            .copied()
            == Some(generation)
    }

    fn mark_shutting_down(&self) {
        self.shutting_down.store(true, Ordering::Release);
    }

    fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }
}

pub(crate) struct HighStereoTransitionEngine {
    sender: Sender<EngineCommand>,
    generations: Arc<GenerationMap>,
    in_flight: Arc<AtomicUsize>,
    waiters: Arc<Mutex<ReleaseWaiterBook>>,
}

impl HighStereoTransitionEngine {
    pub(crate) fn new(
        hardware: Arc<dyn BluetoothAudioHardware>,
        volume: Arc<StereoHfpVolumeController>,
        timing: HighStereoTimingConfig,
    ) -> Self {
        let (sender, receiver) = mpsc::channel();
        let generations = Arc::new(GenerationMap::new());
        let in_flight = Arc::new(AtomicUsize::new(0));
        let waiters = ReleaseWaiterBook::new();
        let worker_gens = generations.clone();
        let worker_in_flight = in_flight.clone();
        let worker_sender = sender.clone();
        let worker_waiters = waiters.clone();
        let _ = thread::Builder::new()
            .name("stereo-hfp-engine".into())
            .spawn(move || {
                let mut worker = Worker {
                    hardware,
                    volume,
                    timing,
                    generations: worker_gens,
                    sender: worker_sender,
                    in_flight: worker_in_flight,
                    waiters: worker_waiters,
                    engaged: HashMap::new(),
                };
                worker.run(receiver);
            });
        Self {
            sender,
            generations,
            in_flight,
            waiters,
        }
    }

    fn enqueue(&self, command: EngineCommand) -> Result<(), EngineCommand> {
        enqueue_counted(&self.sender, &self.in_flight, command)
    }

    #[cfg(test)]
    pub(crate) fn in_flight_count(&self) -> usize {
        self.in_flight.load(Ordering::Acquire)
    }

    pub(crate) fn engage_sync(&self, output_id: u32, input_id: u32) -> HighStereoEngageOutcome {
        if self.generations.is_shutting_down() {
            return HighStereoEngageOutcome::Cancelled;
        }
        let generation = self.generations.next_for(output_id);
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .enqueue(EngineCommand::Engage {
                output_id,
                input_id,
                generation,
                reply,
            })
            .is_err()
        {
            return HighStereoEngageOutcome::Cancelled;
        }
        rx.recv().unwrap_or(HighStereoEngageOutcome::Cancelled)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn release_lease_async(&self, output_id: u32, reason: &'static str) {
        let _ = self.generations.next_for(output_id);
        let _ = self.enqueue(EngineCommand::ReleaseLease {
            output_id,
            reason,
            reply: None,
        });
    }

    #[cfg(test)]
    pub(crate) fn release_lease_sync(&self, output_id: u32, reason: &'static str) {
        let _ = self.generations.next_for(output_id);
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .enqueue(EngineCommand::ReleaseLease {
                output_id,
                reason,
                reply: Some(reply),
            })
            .is_err()
        {
            return;
        }
        let _ = rx.recv();
    }

    /// Registers `callback` directly off-worker so it runs as soon as
    /// `output_id` finishes releasing back to A2DP, or after `max_wait` on an
    /// independent timer even if the transition worker is polling another device.
    pub(crate) fn after_release_for_then(
        &self,
        output_id: u32,
        max_wait: Duration,
        callback: Box<dyn FnOnce() + Send>,
    ) {
        let once: OnceCallback = Arc::new(Mutex::new(Some(callback)));
        let registered = {
            let mut book = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            if book.active_outputs.contains(&output_id) {
                book.waiters
                    .entry(output_id)
                    .or_default()
                    .push(once.clone());
                true
            } else {
                false
            }
        };
        if !registered {
            fire_once(&once);
            return;
        }
        let waiters = self.waiters.clone();
        let _ = thread::Builder::new()
            .name("stereo-hfp-release-waiter".into())
            .spawn(move || {
                if !max_wait.is_zero() {
                    thread::sleep(max_wait);
                }
                // Prune expired entry before firing so the book never accumulates stale arcs.
                {
                    let mut book = waiters.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(list) = book.waiters.get_mut(&output_id) {
                        list.retain(|entry| !Arc::ptr_eq(entry, &once));
                        if list.is_empty() {
                            book.waiters.remove(&output_id);
                        }
                    }
                }
                fire_once(&once);
            });
    }

    #[cfg(test)]
    pub(crate) fn forget_sync(&self, output_id: u32) {
        let _ = self.generations.next_for(output_id);
        let (reply, rx) = mpsc::sync_channel(1);
        if self
            .enqueue(EngineCommand::Forget { output_id, reply })
            .is_err()
        {
            return;
        }
        let _ = rx.recv();
    }

    pub(crate) fn begin_shutdown(&self) {
        self.generations.mark_shutting_down();
    }

    pub(crate) fn shutdown_synchronously(&self) {
        self.generations.mark_shutting_down();
        let (reply, rx) = mpsc::sync_channel(1);
        if self.enqueue(EngineCommand::Shutdown { reply }).is_err() {
            return;
        }
        let _ = rx.recv_timeout(Duration::from_secs(2));
    }
}

fn enqueue_counted(
    sender: &Sender<EngineCommand>,
    in_flight: &AtomicUsize,
    command: EngineCommand,
) -> Result<(), EngineCommand> {
    in_flight.fetch_add(1, Ordering::AcqRel);
    match sender.send(command) {
        Ok(()) => Ok(()),
        Err(err) => {
            in_flight.fetch_sub(1, Ordering::AcqRel);
            Err(err.0)
        }
    }
}

struct Worker {
    hardware: Arc<dyn BluetoothAudioHardware>,
    volume: Arc<StereoHfpVolumeController>,
    timing: HighStereoTimingConfig,
    generations: Arc<GenerationMap>,
    sender: Sender<EngineCommand>,
    in_flight: Arc<AtomicUsize>,
    waiters: Arc<Mutex<ReleaseWaiterBook>>,
    engaged: HashMap<u32, EngagedHeadset>,
}

impl Worker {
    fn run(&mut self, receiver: mpsc::Receiver<EngineCommand>) {
        loop {
            self.process_retries();
            let next_wake = self.next_retry_deadline();
            let command = match next_wake {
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
            if let Some(command) = command {
                self.handle(command);
                self.in_flight.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }

    fn next_retry_deadline(&self) -> Option<Instant> {
        self.engaged
            .values()
            .filter_map(|entry| entry.next_retry_at)
            .min()
    }

    fn process_retries(&mut self) {
        let now = Instant::now();
        let due_retries: Vec<u32> = self
            .engaged
            .iter()
            .filter_map(|(&id, entry)| {
                (entry.leases == 0
                    && entry.pending_release
                    && entry.next_retry_at.is_some_and(|at| at <= now))
                .then_some(id)
            })
            .collect();
        for output_id in due_retries {
            if let Some(entry) = self.engaged.get_mut(&output_id) {
                entry.next_retry_at = None;
            }
            self.perform_release(output_id, "bounded deferred release retry", true, false);
        }
    }

    fn handle(&mut self, command: EngineCommand) {
        match command {
            EngineCommand::Engage {
                output_id,
                input_id,
                generation,
                reply,
            } => {
                let outcome = self.perform_engage(output_id, input_id, generation);
                let _ = reply.send(outcome);
            }
            EngineCommand::ReleaseLease {
                output_id,
                reason,
                reply,
            } => {
                self.release_lease(output_id, reason);
                if let Some(reply) = reply {
                    let _ = reply.send(());
                }
            }
            EngineCommand::RetryPendingRelease { output_id } => {
                let should_retry = self
                    .engaged
                    .get(&output_id)
                    .is_some_and(|h| h.leases == 0 && h.pending_release);
                if should_retry {
                    if let Some(entry) = self.engaged.get_mut(&output_id) {
                        entry.next_retry_at = None;
                    }
                    self.perform_release(output_id, "deferred input idle retry", true, false);
                }
            }
            #[cfg(test)]
            EngineCommand::Forget { output_id, reply } => {
                self.remove_and_notify_waiters(output_id);
                self.volume.reset(output_id);
                let _ = reply.send(());
            }
            EngineCommand::Shutdown { reply } => {
                let ids: Vec<u32> = self.engaged.keys().copied().collect();
                for output_id in ids {
                    self.perform_release(output_id, "app terminating", false, true);
                }
                let _ = reply.send(());
            }
        }
    }

    fn perform_engage(
        &mut self,
        output_id: u32,
        input_id: u32,
        generation: u64,
    ) -> HighStereoEngageOutcome {
        if !self.generations.is_current(output_id, generation) {
            return HighStereoEngageOutcome::Cancelled;
        }
        if !self.hardware.is_alive(output_id) {
            self.remove_and_notify_waiters(output_id);
            return HighStereoEngageOutcome::Failed(BAD_DEVICE_ERROR);
        }

        let profile = self.hardware.current_audio_profile(output_id);
        if let Some(existing) = self.engaged.get_mut(&output_id) {
            if profile == Some(BluetoothAudioProfile::Sco.raw()) {
                existing.input_id = input_id;
                existing.leases += 1;
                existing.pending_release = false;
                existing.retry_attempts = 0;
                existing.next_retry_at = None;
                existing.retry_listener = None;
                let sample_rate = self.hardware.nominal_sample_rate(output_id);
                return HighStereoEngageOutcome::Engaged { sample_rate };
            }
            self.remove_and_notify_waiters(output_id);
        }

        let mut resnapshot_entry_volume = true;
        if profile == Some(BluetoothAudioProfile::Sco.raw()) {
            // A warm SCO left behind by an earlier low-stereo handoff keeps
            // `btfo = 1` ignored, so release to A2DP once when nothing is
            // capturing on this input and re-request the upgrade. Another
            // app's mic session stays untouched. Hex's own stream is closed
            // just before this open, so a busy read gets one settle to let
            // `IsRunningSomewhere` catch up rather than the full release wait.
            let unified_device = input_id == output_id;
            let input_idle =
                input_id == 0 || !self.hardware.is_input_running(input_id, unified_device) || {
                    sleep_if_nonzero(self.timing.post_input_idle_settle);
                    !self.hardware.is_input_running(input_id, unified_device)
                };
            if !input_idle {
                return HighStereoEngageOutcome::WaitingForA2dp;
            }
            // While still in SCO the live level can be the raised SCO volume
            // macOS applied, not the user's A2DP level. Read it before the
            // flip, then wait for macOS to reapply the A2DP level: if it
            // moved, the user's current level wins over the saved one.
            let sco_level = self.hardware.get_virtual_main_volume(output_id);
            let status = self.hardware.set_bluetooth_format(output_id, FORMAT_A2DP);
            if status != 0 {
                return HighStereoEngageOutcome::WaitingForA2dp;
            }
            let reached_a2dp = poll(
                self.timing.a2dp_poll_interval,
                self.timing.a2dp_wait_timeout,
                || {
                    self.hardware.current_audio_profile(output_id)
                        == Some(BluetoothAudioProfile::A2dp.raw())
                },
            );
            if !reached_a2dp {
                return HighStereoEngageOutcome::WaitingForA2dp;
            }
            resnapshot_entry_volume = sco_level.is_some_and(|sco| {
                poll(
                    self.timing.a2dp_volume_restore_poll_interval,
                    self.timing.a2dp_volume_restore_timeout,
                    || {
                        self.hardware
                            .get_virtual_main_volume(output_id)
                            .is_some_and(|level| (level - sco).abs() > 0.005)
                    },
                )
            });
        }

        // Attempt the upgrade even while the output is playing. Skipping here
        // let macOS switch to Low Stereo HFP on its own when the microphone
        // opened, which both dropped the stream at 24 kHz and let the OS
        // raise the headset's SCO volume. Writing `btfo = 1` first keeps the
        // transition (and its volume handoff) under Hex's control; a headset
        // that still settles below 48 kHz is reported through `sample_rate`
        // and retried once playback pauses.
        self.volume
            .prepare_for_entry(output_id, resnapshot_entry_volume);
        if !self.generations.is_current(output_id, generation) {
            self.volume.reset(output_id);
            return HighStereoEngageOutcome::Cancelled;
        }

        let status = self
            .hardware
            .set_bluetooth_format(output_id, FORMAT_STEREO_HFP);
        if status != 0 {
            self.volume.reset(output_id);
            return HighStereoEngageOutcome::Failed(status);
        }
        self.engaged.insert(
            output_id,
            EngagedHeadset {
                input_id,
                leases: 0,
                pending_release: false,
                retry_attempts: 0,
                next_retry_at: None,
                retry_listener: None,
            },
        );
        self.waiters
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_outputs
            .insert(output_id);

        let reached_sco = poll(
            self.timing.sco_poll_interval,
            self.timing.sco_wait_timeout,
            || {
                !self.generations.is_current(output_id, generation)
                    || self.hardware.current_audio_profile(output_id)
                        == Some(BluetoothAudioProfile::Sco.raw())
            },
        );
        if !self.generations.is_current(output_id, generation) {
            self.perform_release(output_id, "engage cancelled after btfo=1", true, false);
            return HighStereoEngageOutcome::Cancelled;
        }
        if !reached_sco {
            self.perform_release(output_id, "btfo=1 did not reach tsco", true, false);
            return HighStereoEngageOutcome::ScoTimeout;
        }

        self.volume.apply_saved_volume_for_idle_entry(output_id);
        sleep_if_nonzero(self.timing.post_sco_settle);
        if !self.generations.is_current(output_id, generation) {
            self.perform_release(output_id, "engage cancelled during settle", true, false);
            return HighStereoEngageOutcome::Cancelled;
        }

        let sample_rate = self.hardware.nominal_sample_rate(output_id);
        if let Some(entry) = self.engaged.get_mut(&output_id) {
            entry.leases = 1;
        }
        HighStereoEngageOutcome::Engaged { sample_rate }
    }

    fn release_lease(&mut self, output_id: u32, reason: &'static str) {
        let should_release = match self.engaged.get_mut(&output_id) {
            Some(entry) => {
                entry.leases = entry.leases.saturating_sub(1);
                entry.leases == 0
            }
            None => false,
        };
        if should_release {
            self.perform_release(output_id, reason, true, false);
        }
    }

    fn perform_release(
        &mut self,
        output_id: u32,
        reason: &'static str,
        wait_for_a2dp: bool,
        force_drop: bool,
    ) {
        let Some(input_id) = self.engaged.get(&output_id).map(|e| e.input_id) else {
            return;
        };
        if !self.hardware.is_alive(output_id) {
            self.remove_and_notify_waiters(output_id);
            self.volume.reset(output_id);
            return;
        }

        let unified_device = input_id == output_id;
        let mut input_still_busy = false;
        if input_id != 0 {
            let idle = poll(
                self.timing.input_idle_poll_interval,
                self.timing.input_idle_timeout,
                || !self.hardware.is_input_running(input_id, unified_device),
            );
            if !idle {
                if !force_drop {
                    tracing::debug!(
                        output_id,
                        input_id,
                        "StereoHFP: another app still holds input IO; deferring btfo=0 without fading"
                    );
                    self.arm_pending_release_retry(output_id, input_id, true);
                    return;
                }
                input_still_busy = true;
            } else {
                sleep_if_nonzero(self.timing.post_input_idle_settle);
            }
        }

        // Skip fading on shutdown (`force_drop` or quitting) or busy input so
        // quitting before async A2DP volume restoration can never leave playback silent.
        let quitting = force_drop
            || self.generations.is_shutting_down()
            || crate::desktop::process_exit::quitting();
        let plan = self
            .volume
            .fade_out_for_release(output_id, input_still_busy || quitting);
        tracing::debug!(
            output_id,
            reason,
            "StereoHFP: releasing High Stereo (btfo=0)"
        );
        let _ = self.hardware.set_bluetooth_format(output_id, FORMAT_A2DP);

        let returned_to_a2dp = if wait_for_a2dp {
            poll(
                self.timing.a2dp_poll_interval,
                self.timing.a2dp_wait_timeout,
                || {
                    !self.hardware.is_alive(output_id)
                        || self.hardware.current_audio_profile(output_id)
                            == Some(BluetoothAudioProfile::A2dp.raw())
                },
            )
        } else {
            true
        };

        if !force_drop
            && !returned_to_a2dp
            && self.hardware.is_alive(output_id)
            && self.hardware.current_audio_profile(output_id)
                == Some(BluetoothAudioProfile::Sco.raw())
        {
            tracing::warn!(
                output_id,
                "StereoHFP: btfo=0 was ignored (still in tsco); restoring SCO volume and retaining ownership"
            );
            self.volume.restore_after_failed_release(output_id, plan);
            self.arm_pending_release_retry(output_id, input_id, false);
            return;
        }

        self.remove_and_notify_waiters(output_id);
        self.volume.complete_release(output_id, plan);
    }

    fn arm_pending_release_retry(
        &mut self,
        output_id: u32,
        input_id: u32,
        waiting_for_input: bool,
    ) {
        let unified_device = input_id == output_id;
        let listener = if input_id != 0 {
            let hw = self.hardware.clone();
            let tx = self.sender.clone();
            let in_flight = self.in_flight.clone();
            self.hardware.add_property_listener(
                input_id,
                PropertyAddress {
                    selector: DEVICE_IS_RUNNING_SOMEWHERE,
                    scope: SCOPE_GLOBAL,
                    element: ELEMENT_MAIN,
                },
                Arc::new(move || {
                    if !hw.is_input_running(input_id, unified_device) {
                        let _ = enqueue_counted(
                            &tx,
                            &in_flight,
                            EngineCommand::RetryPendingRelease { output_id },
                        );
                    }
                }),
            )
        } else {
            None
        };

        let mut schedule_immediate = false;
        if let Some(entry) = self.engaged.get_mut(&output_id) {
            entry.pending_release = true;
            entry.retry_listener = listener;
            let input_still_running =
                input_id != 0 && self.hardware.is_input_running(input_id, unified_device);
            if waiting_for_input && unified_device && input_still_running {
                // On a unified device, ongoing playback keeps `IsRunningSomewhere`
                // true even after another app drops the mic, so keep a low-frequency
                // input-only poll armed without exhausting btfo retry attempts.
                entry.next_retry_at =
                    Some(Instant::now() + self.timing.unified_input_poll_interval);
            } else {
                entry.retry_attempts += 1;
                if input_id != 0 && !input_still_running {
                    schedule_immediate = entry.retry_attempts <= MAX_PENDING_RELEASE_RETRIES;
                }
                if !schedule_immediate && entry.retry_attempts <= MAX_PENDING_RELEASE_RETRIES {
                    entry.next_retry_at =
                        Some(Instant::now() + self.timing.deferred_release_retry_interval);
                } else {
                    entry.next_retry_at = None;
                }
            }
        }
        if schedule_immediate {
            let _ = enqueue_counted(
                &self.sender,
                &self.in_flight,
                EngineCommand::RetryPendingRelease { output_id },
            );
        }
    }

    fn remove_and_notify_waiters(&mut self, output_id: u32) {
        self.engaged.remove(&output_id);
        let callbacks = {
            let mut book = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            book.active_outputs.remove(&output_id);
            book.waiters.remove(&output_id).unwrap_or_default()
        };
        for cb in callbacks {
            fire_once(&cb);
        }
    }
}

fn poll(interval: Duration, timeout: Duration, mut condition: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        if condition() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        sleep_if_nonzero(interval);
    }
}

fn sleep_if_nonzero(duration: Duration) {
    if !duration.is_zero() {
        thread::sleep(duration);
    }
}
