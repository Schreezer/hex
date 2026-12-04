//! Bluetooth microphone lifecycle and media-aware teardown for macOS dictation.
//!
//! Opening a Bluetooth input on macOS normally switches the headset out of
//! stereo A2DP into bidirectional hands-free call audio (`bluetoothd` claims
//! paired AirPods L2CAP / DoAP / AACP channels exclusively in user space). On
//! macOS 26+ with AirPods Pro 2+ or AirPods 4, Hex upgrades supported headsets
//! into 48 kHz Stereo HFP via `BTAudioHALPlugin`'s `btfo` property before
//! opening the capture stream whenever output audio is idle, and restores
//! A2DP volume and L/R balance across transitions (`crate::audio::stereo_hfp`).
//! By default startup leaves a Bluetooth input closed, paused or active media
//! closes it at `0 s` before resuming, and a quiet room holds a `20 s` burst
//! window. With **Labs › Keep Bluetooth microphone warm**
//! (`labs.keep_bluetooth_mic_warm`) on, Hex keeps the Bluetooth input open
//! across dictations so every utterance starts in `<100 ms` without profile
//! switching or spatial recentering. An idle open waits while Stereo HFP
//! output is playing so ambient music is not pulled into call audio before a
//! dictation needs the microphone; a dictation open upgrades the link ahead
//! of the capture.

#[cfg(test)]
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::mpsc::SyncSender;
use std::time::{Duration, Instant};

use crate::audio::recording_environment::RecordingEnvironmentSession;
use crate::audio::{CaptureInstant, RecoveringAudioInput};
use crate::dictation::Finish;
use crate::feedback;

/// Quiet post-dictation burst window for a Bluetooth microphone.
pub(super) const BLUETOOTH_BURST_WINDOW: Duration = Duration::from_secs(20);
const OUTPUT_POLL_INTERVAL: Duration = Duration::from_millis(500);
const BUSY_UPGRADE_BACKOFF_INITIAL: Duration = Duration::from_secs(2);
const BUSY_UPGRADE_BACKOFF_MAX: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct BluetoothPolicy {
    deadline: Option<Instant>,
    last_output_check: Option<Instant>,
    waiting_for_idle_output: bool,
    degraded_recovery_used: bool,
    next_busy_upgrade_at: Option<Instant>,
    busy_upgrade_backoff: Option<Duration>,
    #[cfg(test)]
    keep_warm: Option<bool>,
    #[cfg(test)]
    probe: Option<Arc<dyn Fn() -> Option<bool> + Send + Sync>>,
    #[cfg(test)]
    stereo_hfp_busy_probe: Option<Arc<dyn Fn() -> bool + Send + Sync>>,
}

impl BluetoothPolicy {
    pub(super) fn clear(&mut self) {
        self.deadline = None;
        self.last_output_check = None;
        self.waiting_for_idle_output = false;
    }

    pub(super) fn reset_degraded_recovery(&mut self) {
        self.degraded_recovery_used = false;
        self.next_busy_upgrade_at = None;
        self.busy_upgrade_backoff = None;
    }

    pub(super) fn waiting_for_idle_output(&self) -> bool {
        self.waiting_for_idle_output
    }

    fn stereo_hfp_output_busy(
        &self,
        device_override: Option<&str>,
        selected_device: Option<&str>,
    ) -> bool {
        #[cfg(test)]
        if let Some(probe) = &self.stereo_hfp_busy_probe {
            return probe();
        }
        crate::audio::stereo_hfp::is_output_busy_for_idle_upgrade(device_override, selected_device)
    }

    pub(super) fn keeps_warm(&self) -> bool {
        #[cfg(test)]
        if let Some(keep_warm) = self.keep_warm {
            return keep_warm;
        }
        crate::labs::keep_bluetooth_mic_warm()
    }

    pub(super) fn other_output_running(&mut self, now: Instant) -> bool {
        self.last_output_check = Some(now);
        #[cfg(test)]
        if let Some(probe) = &self.probe {
            return probe() == Some(true);
        }
        crate::microphone_activity::any_other_process_running_output() == Some(true)
    }

    pub(super) fn arm(&mut self, now: Instant, window: Duration) {
        self.deadline = Some(now + window);
        self.last_output_check = Some(now);
    }

    pub(super) fn may_close_when_idle(&mut self, now: Instant, window: Duration) -> bool {
        if window.is_zero() {
            self.clear();
            return true;
        }
        let due_poll = self.deadline.is_none()
            || self
                .last_output_check
                .is_none_or(|at| now.saturating_duration_since(at) >= OUTPUT_POLL_INTERVAL);
        if due_poll && self.other_output_running(now) {
            self.clear();
            return true;
        }
        let deadline = (*self.deadline.get_or_insert(now + window)).min(now + window);
        self.deadline = Some(deadline);
        if now >= deadline {
            self.clear();
            return true;
        }
        false
    }

    #[cfg(test)]
    pub(super) fn set_keep_warm_for_test(&mut self, keep_warm: Option<bool>) {
        self.keep_warm = keep_warm;
    }

    #[cfg(test)]
    pub(super) fn set_output_probe_for_test(
        &mut self,
        probe: impl Fn() -> Option<bool> + Send + Sync + 'static,
    ) {
        self.probe = Some(Arc::new(probe));
    }

    #[cfg(test)]
    pub(super) fn set_stereo_hfp_busy_probe_for_test(
        &mut self,
        probe: impl Fn() -> bool + Send + Sync + 'static,
    ) {
        self.stereo_hfp_busy_probe = Some(Arc::new(probe));
    }
}

pub(super) fn open_initial_input(
    device_override: Option<&str>,
    selection_revision: u64,
    selected_device: Option<&str>,
    release_while_idle: bool,
    bluetooth_lookup: impl FnOnce(Option<&str>, Option<&str>) -> Option<String>,
) -> (RecoveringAudioInput, Option<String>) {
    let keep_warm = crate::labs::keep_bluetooth_mic_warm()
        && !crate::audio::stereo_hfp::is_output_busy_for_idle_upgrade(
            device_override,
            selected_device,
        );
    open_initial_input_with(
        device_override,
        selection_revision,
        selected_device,
        release_while_idle,
        keep_warm,
        bluetooth_lookup,
    )
}

pub(super) fn open_initial_input_with(
    device_override: Option<&str>,
    selection_revision: u64,
    selected_device: Option<&str>,
    release_while_idle: bool,
    keep_bluetooth_warm: bool,
    bluetooth_lookup: impl FnOnce(Option<&str>, Option<&str>) -> Option<String>,
) -> (RecoveringAudioInput, Option<String>) {
    if release_while_idle {
        return (
            RecoveringAudioInput::closed(device_override, selection_revision, selected_device),
            None,
        );
    }
    if !keep_bluetooth_warm && let Some(name) = bluetooth_lookup(device_override, selected_device) {
        let input = RecoveringAudioInput::closed_for_bluetooth(
            device_override,
            selection_revision,
            selected_device,
        );
        return (input, Some(name));
    }
    (
        RecoveringAudioInput::open(device_override, selection_revision, selected_device),
        None,
    )
}

impl super::Owner {
    pub(super) fn closes_for_bluetooth(&self) -> bool {
        self.is_bluetooth() && !self.bluetooth_policy.keeps_warm()
    }

    pub(super) fn try_defer_busy_bluetooth_selection(
        &mut self,
        revision: u64,
        device: Option<&str>,
    ) -> bool {
        if self.input.device_override().is_some()
            || !self.bluetooth_policy.keeps_warm()
            || !self.input_idle()
            || self.release_while_idle
            || !self
                .bluetooth_policy
                .stereo_hfp_output_busy(self.input.device_override(), device)
        {
            return false;
        }
        self.bluetooth_policy.reset_degraded_recovery();
        self.close_input();
        self.input.defer_bluetooth_selection(revision, device);
        self.bluetooth_policy.waiting_for_idle_output = true;
        self.note_open();
        true
    }

    pub(super) fn request_idle_bluetooth_open(&mut self) {
        if self.capture_idle()
            && self
                .bluetooth_policy
                .stereo_hfp_output_busy(self.input.device_override(), self.input.selected_device())
        {
            self.bluetooth_policy.waiting_for_idle_output = true;
        } else {
            self.bluetooth_policy.waiting_for_idle_output = false;
            self.input.request_open();
        }
    }

    pub(super) fn after_selecting_microphone(&mut self, was_bluetooth: bool, device: Option<&str>) {
        self.bluetooth_policy.reset_degraded_recovery();
        if was_bluetooth && !self.release_while_idle && self.input_idle() && !self.input.is_active()
        {
            if !self.bluetooth_policy.keeps_warm()
                && let Some(name) = crate::audio::bluetooth_idle_device(None, device)
            {
                *self
                    .state
                    .device_name
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) = name;
            } else if self.bluetooth_policy.keeps_warm() && self.is_bluetooth() {
                self.request_idle_bluetooth_open();
            } else {
                self.input.request_open();
            }
        }
    }

    fn bluetooth_idle_window(&self) -> Duration {
        if !self.release_while_idle {
            return BLUETOOTH_BURST_WINDOW;
        }
        self.linger
            .configured_window()
            .map_or(Duration::ZERO, |window| window.min(BLUETOOTH_BURST_WINDOW))
    }

    pub(super) fn finish_capture(
        &mut self,
        at: CaptureInstant,
        tail: Duration,
        reply: SyncSender<Finish>,
    ) {
        self.capture.limit_stream_to(at, tail);
        self.drain_through(at);
        let bluetooth = self.closes_for_bluetooth();
        let announced = matches!(self.slot, super::CaptureSlot::Recording { .. })
            && !tail.is_zero()
            && self.capture.would_transcribe(at);
        if !bluetooth && announced {
            self.capture
                .end_recording_environment_then(feedback::deferred_stop());
        }
        let tone = if bluetooth {
            Duration::ZERO
        } else {
            feedback::stop_tone_length()
        };
        let (tail, deferred) = if announced {
            self.drain_tail(at, tone)
        } else {
            (tail, None)
        };
        self.capture.apply_suppression_report();
        let environment = bluetooth
            .then(|| self.capture.take_recording_environment())
            .flatten();
        let mut finish = match self.slot {
            super::CaptureSlot::Pending(_) => {
                if !self.capture_sink_open() {
                    self.input.cancel_open();
                }
                Finish::Discard
            }
            super::CaptureSlot::Recording { .. } => self.capture.finish_with_tail(at, tail),
            super::CaptureSlot::Idle => Finish::Discard,
        };
        self.leave();
        if bluetooth {
            self.teardown_bluetooth_environment(environment, announced);
        }
        if let Finish::Transcribe(clip) = &mut finish {
            clip.set_source(self.clip_source());
            if clip.is_digital_silence() {
                self.reopen_silent_stream();
            }
        }
        let _ = reply.send(finish);
        if let Some(event) = deferred {
            self.handle_input(event);
        }
    }

    pub(super) fn teardown_bluetooth_environment(
        &mut self,
        environment: Option<RecordingEnvironmentSession>,
        announced: bool,
    ) {
        let now = Instant::now();
        let paused_media = environment
            .as_ref()
            .is_some_and(RecordingEnvironmentSession::paused_media);
        let window = self.bluetooth_idle_window();
        let close_now = paused_media
            || self.away
            || window.is_zero()
            || self.bluetooth_policy.other_output_running(now);
        let stereo_hfp_output = self.input.stereo_hfp_output_id();
        if !self.capture_sink_open() {
            if close_now {
                self.linger.clear();
                self.bluetooth_policy.clear();
                if self.input.is_active() {
                    self.close_input();
                }
            } else if self.input.is_open() {
                self.bluetooth_policy.arm(now, window);
            }
        }
        let finish_env = move || match (environment, announced) {
            (Some(session), true) => session.end_then(feedback::deferred_stop()),
            (None, true) => feedback::deferred_stop()(),
            (Some(session), false) => drop(session),
            (None, false) => {}
        };
        if paused_media && let Some(output_id) = stereo_hfp_output {
            // Sequence media resume asynchronously after this headset's btfo=0
            // finishes (with a bounded fallback) so Owner returns the clip immediately.
            crate::audio::stereo_hfp::after_release_for_then(
                output_id,
                Duration::from_secs(1),
                Box::new(finish_env),
            );
        } else {
            finish_env();
        }
    }

    pub(super) fn reconcile_input_at(&mut self, now: Instant) {
        // Derive Stereo HFP suppression from the active dictation slot so
        // Screenshots-only capture sinks (even with an unacknowledged shortcut
        // event) never upgrade Bluetooth across stalls or after dictation ends.
        self.input.set_stereo_hfp_suppressed(
            self.capture_sink_open() && matches!(self.slot, super::CaptureSlot::Idle),
        );
        let keep_bluetooth_warm = self.bluetooth_policy.keeps_warm();
        if !keep_bluetooth_warm || self.away {
            self.bluetooth_policy.reset_degraded_recovery();
        }
        self.input
            .request_voice_isolation(crate::labs::voice_isolation(), self.input_idle());
        if self.capture_sink_open() || (!self.closes_for_bluetooth() && !self.release_while_idle) {
            if self.release_while_idle {
                self.linger.may_close(now, true);
            }
            self.bluetooth_policy.clear();
            if !self.input.is_active() {
                if self.is_bluetooth() && keep_bluetooth_warm && !self.capture_sink_open() {
                    self.request_idle_bluetooth_open();
                } else {
                    self.input.request_recovery();
                    self.state.recovering.store(true, Ordering::Release);
                }
            } else if self.input.is_open()
                && self.is_bluetooth()
                && keep_bluetooth_warm
                && !self.capture_sink_open()
                && self.capture_idle()
            {
                if !self.input.needs_stereo_hfp_upgrade() {
                    self.bluetooth_policy.next_busy_upgrade_at = None;
                    self.bluetooth_policy.busy_upgrade_backoff = None;
                    // A lease that reached 48 kHz clears the one-shot guard:
                    // a later degraded open (for example a hotkey during
                    // playback on a system that settles at 24 kHz) may retry
                    // once more when playback pauses.
                    self.bluetooth_policy.degraded_recovery_used = false;
                } else {
                    let is_busy_fallback = self.input.is_stereo_hfp_busy_fallback();
                    let retry_allowed = if is_busy_fallback {
                        self.bluetooth_policy
                            .next_busy_upgrade_at
                            .is_none_or(|at| now >= at)
                    } else {
                        !self.bluetooth_policy.degraded_recovery_used
                    };
                    if retry_allowed {
                        // Scope playback check to the paired Bluetooth output
                        // device so audio playing on speakers/HDMI does not
                        // block recovery on idle AirPods.
                        let output_busy = {
                            #[cfg(test)]
                            if let Some(probe) = &self.bluetooth_policy.stereo_hfp_busy_probe {
                                probe()
                            } else {
                                self.input.is_stereo_hfp_output_running()
                            }
                            #[cfg(not(test))]
                            {
                                self.input.is_stereo_hfp_output_running()
                            }
                        };
                        if !output_busy {
                            if is_busy_fallback {
                                let backoff = self
                                    .bluetooth_policy
                                    .busy_upgrade_backoff
                                    .map_or(BUSY_UPGRADE_BACKOFF_INITIAL, |d| {
                                        d.saturating_mul(2).min(BUSY_UPGRADE_BACKOFF_MAX)
                                    });
                                self.bluetooth_policy.busy_upgrade_backoff = Some(backoff);
                                self.bluetooth_policy.next_busy_upgrade_at = Some(now + backoff);
                            } else {
                                self.bluetooth_policy.degraded_recovery_used = true;
                            }
                            tracing::info!(
                                "reopening idle warm Bluetooth microphone to upgrade Stereo HFP to 48 kHz"
                            );
                            self.close_input();
                            self.input.request_open();
                        }
                    }
                }
            }
            self.note_open();
            return;
        }
        let busy = !self.capture_idle();
        if !self.closes_for_bluetooth() {
            if self.input.is_active() && ((self.away && !busy) || self.linger.may_close(now, busy))
            {
                self.linger.clear();
                self.close_input();
            }
        } else if busy {
            self.linger.may_close(now, true);
            self.bluetooth_policy.clear();
        } else if self.input.is_active() {
            let window = self.bluetooth_idle_window();
            if self.away || self.bluetooth_policy.may_close_when_idle(now, window) {
                self.linger.clear();
                self.bluetooth_policy.clear();
                self.close_input();
            }
        }
        self.note_open();
    }
}

#[cfg(test)]
mod tests;
