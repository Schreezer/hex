//! macOS 26+ 48 kHz Stereo HFP support for AirPods Pro 2+ and AirPods 4.
//!
//! Apple's `BTAudioHALPlugin.driver` exposes four undocumented CoreAudio
//! properties on paired Bluetooth output devices (`shsp`, `shen`, `btfo`,
//! `avcp`). Writing `btfo = 1` while the output device is idle and in A2DP
//! (`tacl`) switches the headset into 48 kHz Stereo HFP (`tsco`) instead of
//! 16 kHz mono or 24 kHz Low Stereo SCO, keeping music in full-range stereo
//! while the microphone stays warm under **Labs › Keep Bluetooth microphone
//! warm**.
//!
//! Adapted from Airband (MIT, https://tangled.org/kaeden.codes/airband).

pub(crate) mod engine;
#[cfg(target_os = "macos")]
mod hardware;
pub(crate) mod volume;

#[cfg(test)]
mod tests;

use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::{Mutex, OnceLock};
#[cfg(target_os = "macos")]
use std::time::Duration;

/// `'shsp'` — `kBluetoothAudioDevicePropertyStereoHFPSupported` (`u32`: 0 or 1).
#[cfg(target_os = "macos")]
pub(crate) const STEREO_HFP_SUPPORTED: u32 = u32::from_be_bytes(*b"shsp");
/// `'shen'` — `kBluetoothAudioDevicePropertyStereoHFPEnabled` (`u32`: 0 or 1).
#[cfg(target_os = "macos")]
pub(crate) const STEREO_HFP_ENABLED: u32 = u32::from_be_bytes(*b"shen");
/// `'btfo'` — `kBluetoothAudioDevicePropertyFormat` (`CFDictionary`).
#[cfg(target_os = "macos")]
pub(crate) const BLUETOOTH_FORMAT: u32 = u32::from_be_bytes(*b"btfo");
/// `'avcp'` — `kBluetoothAudioDevicePropertyCurrentAudioProfile` (`u32` FourCC).
pub(crate) const CURRENT_AUDIO_PROFILE: u32 = u32::from_be_bytes(*b"avcp");
/// `'gone'` — `kAudioDevicePropertyDeviceIsRunningSomewhere`.
pub(crate) const DEVICE_IS_RUNNING_SOMEWHERE: u32 = u32::from_be_bytes(*b"gone");
/// `'vmvc'` — `kAudioHardwareServiceDeviceProperty_VirtualMainVolume`.
pub(crate) const VIRTUAL_MAIN_VOLUME: u32 = u32::from_be_bytes(*b"vmvc");
/// `'volm'` — `kAudioDevicePropertyVolumeScalar`.
pub(crate) const VOLUME_SCALAR: u32 = u32::from_be_bytes(*b"volm");

pub(crate) const SCOPE_GLOBAL: u32 = u32::from_be_bytes(*b"glob");
pub(crate) const SCOPE_OUTPUT: u32 = u32::from_be_bytes(*b"outp");
pub(crate) const ELEMENT_MAIN: u32 = 0;
pub(crate) const ELEMENT_WILDCARD: u32 = 0xFFFF_FFFF;

#[cfg(target_os = "macos")]
pub(crate) const FORMAT_DICT_KEY: &str = "kBluetoothAudioDevicePropertyFormat";
/// Returns the headset to standard stereo A2DP (`'tacl'`).
pub(crate) const FORMAT_A2DP: u32 = 0;
/// Requests 48 kHz High Stereo HFP (`'tsco'`).
pub(crate) const FORMAT_STEREO_HFP: u32 = 1;

/// Minimum nominal sample rate considered 48 kHz High Stereo HFP (below this
/// is 24 kHz Low Stereo or 16 kHz mono).
pub(crate) const HIGH_STEREO_MIN_SAMPLE_RATE: f64 = 44_100.0;

/// Active Bluetooth audio profile FourCC returned by `'avcp'`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub(crate) enum BluetoothAudioProfile {
    /// `'tacl'` — A2DP (output-only stereo).
    A2dp = u32::from_be_bytes(*b"tacl"),
    /// `'tsco'` — SCO / Stereo HFP (bidirectional).
    Sco = u32::from_be_bytes(*b"tsco"),
}

impl BluetoothAudioProfile {
    pub(crate) const fn raw(self) -> u32 {
        self as u32
    }
}

/// CoreAudio property address without platform-specific FFI types.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) struct PropertyAddress {
    pub(crate) selector: u32,
    pub(crate) scope: u32,
    pub(crate) element: u32,
}

/// RAII token that unregisters a property listener when dropped.
pub(crate) struct ListenerToken(#[allow(dead_code)] Box<dyn Send + Sync>);

impl ListenerToken {
    pub(crate) fn new<T: Send + Sync + 'static>(inner: T) -> Self {
        Self(Box::new(inner))
    }
}

/// Paired Bluetooth audio devices (output owns `btfo`/`avcp`/volume; input owns capture IO).
#[cfg(target_os = "macos")]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct StereoHfpPair {
    pub(crate) output_id: u32,
    pub(crate) input_id: u32,
}

/// Abstraction over CoreAudio Bluetooth device queries and mutations so the
/// transition engine and volume controller are deterministically unit-tested.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) trait BluetoothAudioHardware: Send + Sync {
    fn is_alive(&self, device_id: u32) -> bool;
    fn is_running_somewhere(&self, device_id: u32) -> bool;
    /// Whether input IO is currently running on `input_id`. For unified
    /// input/output devices (`unified_device == true`), checks input-direction
    /// activity so playback alone does not hold release pending.
    fn is_input_running(&self, input_id: u32, unified_device: bool) -> bool {
        let _ = unified_device;
        self.is_running_somewhere(input_id)
    }
    fn nominal_sample_rate(&self, device_id: u32) -> f64;
    fn stereo_hfp_supported(&self, device_id: u32) -> bool;
    fn stereo_hfp_enabled(&self, device_id: u32) -> bool;
    fn is_format_settable(&self, device_id: u32) -> bool;
    fn current_audio_profile(&self, device_id: u32) -> Option<u32>;
    fn set_bluetooth_format(&self, device_id: u32, format: u32) -> i32;

    fn get_virtual_main_volume(&self, device_id: u32) -> Option<f32>;
    fn has_settable_volume(&self, device_id: u32, element: u32) -> bool;
    fn get_channel_volume(&self, device_id: u32, element: u32) -> Option<f32>;
    fn set_channel_volume(&self, device_id: u32, element: u32, volume: f32) -> i32;
    fn set_virtual_main_volume(&self, device_id: u32, volume: f32) -> i32;

    fn add_property_listener(
        &self,
        object_id: u32,
        address: PropertyAddress,
        callback: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<ListenerToken>;

    fn can_use_stereo_hfp(&self, output_id: u32) -> bool {
        output_id != 0
            && self.is_alive(output_id)
            && self.stereo_hfp_supported(output_id)
            && self.stereo_hfp_enabled(output_id)
            && self.is_format_settable(output_id)
    }
}

/// Per-output coordination with Hex's recording suppression (Mute / Duck) so
/// suppression checks and volume writes are serialized on the same device.
pub(crate) trait OutputSuppressionCoordinator: Send + Sync {
    fn is_suppressed(&self, output_id: u32) -> bool;
    fn with_unsuppressed(&self, output_id: u32, write: &mut dyn FnMut() -> bool) -> bool;
}

#[cfg(target_os = "macos")]
pub(crate) use session::{
    StereoHfpLease, StereoHfpPrepareResult, after_release_for_then, begin_shutdown,
    is_output_busy_for_idle_upgrade, is_output_device_running, prepare_for_bluetooth_input,
    shutdown_synchronously,
};

#[cfg(target_os = "macos")]
mod session {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::engine::{
        HighStereoEngageOutcome, HighStereoTimingConfig, HighStereoTransitionEngine,
    };
    use super::hardware::CoreAudioBluetoothHardware;
    use super::volume::{StereoHfpTransitionConfig, StereoHfpVolumeController};
    use super::*;

    /// Process-wide shutdown guard checked even before `SESSION` initializes,
    /// so a detached opener racing quit cannot lazily spin up a session and
    /// write `btfo = 1`.
    static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

    struct RecordingEnvCoordinator;

    impl OutputSuppressionCoordinator for RecordingEnvCoordinator {
        fn is_suppressed(&self, output_id: u32) -> bool {
            crate::audio::recording_environment::is_output_suppressed(output_id)
        }

        fn with_unsuppressed(&self, output_id: u32, write: &mut dyn FnMut() -> bool) -> bool {
            crate::audio::recording_environment::with_unsuppressed_output(output_id, write)
        }
    }

    struct IdleWaiter {
        output_id: u32,
        _listener: Option<ListenerToken>,
    }

    struct StereoHfpSession {
        hardware: Arc<CoreAudioBluetoothHardware>,
        engine: Arc<HighStereoTransitionEngine>,
        idle_waiter: Mutex<Option<IdleWaiter>>,
    }

    impl StereoHfpSession {
        fn new() -> Self {
            let hardware = Arc::new(CoreAudioBluetoothHardware);
            let volume = Arc::new(StereoHfpVolumeController::new(
                hardware.clone(),
                StereoHfpTransitionConfig::default(),
                Arc::new(RecordingEnvCoordinator),
            ));
            let engine = Arc::new(HighStereoTransitionEngine::new(
                hardware.clone(),
                volume,
                HighStereoTimingConfig::default(),
            ));
            Self {
                hardware,
                engine,
                idle_waiter: Mutex::new(None),
            }
        }

        fn clear_idle_waiter(&self) {
            *self
                .idle_waiter
                .lock()
                .unwrap_or_else(|error| error.into_inner()) = None;
        }

        fn watch_output_until_idle(&self, output_id: u32) {
            let mut waiter = self
                .idle_waiter
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if waiter.as_ref().is_some_and(|w| w.output_id == output_id) {
                return;
            }
            let hw = self.hardware.clone();
            let listener = self.hardware.add_property_listener(
                output_id,
                PropertyAddress {
                    selector: DEVICE_IS_RUNNING_SOMEWHERE,
                    scope: SCOPE_GLOBAL,
                    element: ELEMENT_MAIN,
                },
                Arc::new(move || {
                    if !hw.is_running_somewhere(output_id) {
                        crate::audio::routes::notify_input_route_changed();
                    }
                }),
            );
            *waiter = Some(IdleWaiter {
                output_id,
                _listener: listener,
            });
        }
    }

    static SESSION: OnceLock<StereoHfpSession> = OnceLock::new();

    fn session() -> &'static StereoHfpSession {
        SESSION.get_or_init(StereoHfpSession::new)
    }

    fn disabled_for_environment() -> bool {
        cfg!(test)
            || SHUTTING_DOWN.load(Ordering::Acquire)
            || crate::audio::audio_output_disabled()
            || crate::audio::uses_fixture()
    }

    /// Outcome of attempting a macOS 48 kHz Stereo HFP upgrade before opening a
    /// Bluetooth dictation stream.
    pub(crate) enum StereoHfpPrepareResult {
        Engaged(StereoHfpLease),
        /// Headset supports Stereo HFP, but its paired output was busy (or
        /// another app held SCO) so this open fell back to the default profile
        /// and should retry once playback on `output_id` stops.
        BusyFallback {
            output_id: u32,
            unified_device: bool,
        },
        /// Headset does not support Stereo HFP, or feature is disabled/quitting.
        Unavailable,
    }

    /// Whether playback is currently running on `output_id`. On a unified
    /// input/output device, `is_running_somewhere` sees Hex's own warm mic, so
    /// check whether any other process is running output on `output_id`.
    pub(crate) fn is_output_device_running(output_id: u32, unified_device: bool) -> bool {
        if output_id == 0 {
            return false;
        }
        if unified_device {
            return crate::microphone_activity::any_other_process_running_output_on(output_id)
                == Some(true);
        }
        SESSION
            .get()
            .is_some_and(|s| s.hardware.is_running_somewhere(output_id))
    }

    /// Holds an active Stereo HFP lease for an open Bluetooth `AudioInput`.
    /// Must be dropped *after* `_stream` so CoreAudio input IO stops before
    /// `Drop` queues `btfo = 0`.
    pub(crate) struct StereoHfpLease {
        output_id: u32,
        unified_device: bool,
        sample_rate: f64,
    }

    impl StereoHfpLease {
        pub(crate) fn output_id(&self) -> u32 {
            self.output_id
        }

        /// Whether this Stereo HFP handoff landed below 48 kHz High Stereo
        /// (e.g. 24 kHz Low Stereo because playback raced in during `btfo=1`).
        pub(crate) fn is_degraded(&self) -> bool {
            self.sample_rate > 0.0 && self.sample_rate < HIGH_STEREO_MIN_SAMPLE_RATE
        }

        /// Whether playback is currently running on the leased output device.
        pub(crate) fn is_output_running(&self) -> bool {
            is_output_device_running(self.output_id, self.unified_device)
        }
    }

    impl Drop for StereoHfpLease {
        fn drop(&mut self) {
            if let Some(session) = SESSION.get() {
                session
                    .engine
                    .release_lease_async(self.output_id, "bluetooth input closed");
            }
        }
    }

    /// Attempts to upgrade the paired AirPods output into 48 kHz Stereo HFP
    /// (`btfo = 1`) before opening a `cpal` capture stream on `input_uid`.
    ///
    /// Called only for dictation opens while **Labs › Keep Bluetooth microphone
    /// warm** is enabled.
    pub(crate) fn prepare_for_bluetooth_input(input_uid: Option<&str>) -> StereoHfpPrepareResult {
        if disabled_for_environment() {
            return StereoHfpPrepareResult::Unavailable;
        }
        let Some(input_uid) = input_uid else {
            return StereoHfpPrepareResult::Unavailable;
        };
        let session = session();
        if SHUTTING_DOWN.load(Ordering::Acquire) {
            return StereoHfpPrepareResult::Unavailable;
        }
        let Some(pair) = session.hardware.resolve_pair_for_input_uid(input_uid) else {
            return StereoHfpPrepareResult::Unavailable;
        };
        if !session.hardware.can_use_stereo_hfp(pair.output_id) {
            return StereoHfpPrepareResult::Unavailable;
        }

        session.clear_idle_waiter();
        match session.engine.engage_sync(pair.output_id, pair.input_id) {
            HighStereoEngageOutcome::Engaged { sample_rate } => {
                if sample_rate >= HIGH_STEREO_MIN_SAMPLE_RATE {
                    tracing::info!(
                        output_id = pair.output_id,
                        input_id = pair.input_id,
                        sample_rate,
                        "engaged macOS 48 kHz Stereo HFP before opening Bluetooth microphone"
                    );
                } else {
                    tracing::warn!(
                        output_id = pair.output_id,
                        input_id = pair.input_id,
                        sample_rate,
                        "macOS Stereo HFP settled below 48 kHz (low stereo or mono); will retry once playback pauses"
                    );
                }
                StereoHfpPrepareResult::Engaged(StereoHfpLease {
                    output_id: pair.output_id,
                    unified_device: pair.output_id == pair.input_id,
                    sample_rate,
                })
            }
            HighStereoEngageOutcome::OutputBusy => {
                tracing::debug!(
                    output_id = pair.output_id,
                    "Bluetooth output is playing; skipping Stereo HFP upgrade to avoid 24 kHz fallback"
                );
                StereoHfpPrepareResult::BusyFallback {
                    output_id: pair.output_id,
                    unified_device: pair.output_id == pair.input_id,
                }
            }
            HighStereoEngageOutcome::WaitingForA2dp => {
                tracing::debug!(
                    output_id = pair.output_id,
                    "Bluetooth output is already in SCO; skipping btfo=1"
                );
                StereoHfpPrepareResult::BusyFallback {
                    output_id: pair.output_id,
                    unified_device: pair.output_id == pair.input_id,
                }
            }
            HighStereoEngageOutcome::ScoTimeout => {
                tracing::warn!(
                    output_id = pair.output_id,
                    "Stereo HFP did not reach 'tsco' after btfo=1; released back to A2DP"
                );
                StereoHfpPrepareResult::Unavailable
            }
            HighStereoEngageOutcome::Failed(status) => {
                tracing::warn!(
                    output_id = pair.output_id,
                    status,
                    "failed to engage macOS Stereo HFP; falling back to default Bluetooth profile"
                );
                StereoHfpPrepareResult::Unavailable
            }
            HighStereoEngageOutcome::Cancelled => StereoHfpPrepareResult::Unavailable,
        }
    }

    /// Returns `true` when the configured Bluetooth input supports 48 kHz Stereo
    /// HFP, is currently in A2DP (`tacl`), and its paired output is actively
    /// playing audio.
    pub(crate) fn is_output_busy_for_idle_upgrade(
        device_override: Option<&str>,
        selected_device: Option<&str>,
    ) -> bool {
        if disabled_for_environment() {
            return false;
        }
        let Some(input_uid) =
            crate::audio::open::bluetooth_idle_device_uid(device_override, selected_device)
        else {
            if let Some(session) = SESSION.get() {
                session.clear_idle_waiter();
            }
            return false;
        };
        let session = session();
        let Some(pair) = session.hardware.resolve_pair_for_input_uid(&input_uid) else {
            session.clear_idle_waiter();
            return false;
        };
        if !session.hardware.can_use_stereo_hfp(pair.output_id) {
            session.clear_idle_waiter();
            return false;
        }
        let in_a2dp = session.hardware.current_audio_profile(pair.output_id)
            == Some(BluetoothAudioProfile::A2dp.raw());
        let output_busy = in_a2dp && session.hardware.is_running_somewhere(pair.output_id);
        if output_busy {
            session.watch_output_until_idle(pair.output_id);
        } else {
            session.clear_idle_waiter();
        }
        output_busy
    }

    /// Runs `callback` once `output_id` finishes releasing back to A2DP (or
    /// when `max_wait` elapses if another app keeps SCO pinned), without
    /// blocking the dictation owner thread.
    pub(crate) fn after_release_for_then(
        output_id: u32,
        max_wait: Duration,
        callback: Box<dyn FnOnce() + Send>,
    ) {
        if let Some(session) = SESSION.get() {
            session
                .engine
                .after_release_for_then(output_id, max_wait, callback);
        } else {
            callback();
        }
    }

    /// Marks Stereo HFP as shutting down before audio workers stop so ordinary
    /// lease drops during quit skip fading playback to zero and reject new
    /// engages immediately.
    pub(crate) fn begin_shutdown() {
        SHUTTING_DOWN.store(true, Ordering::Release);
        if let Some(session) = SESSION.get() {
            session.clear_idle_waiter();
            session.engine.begin_shutdown();
        }
    }

    /// Synchronously rejects new engages (even if the session has not
    /// initialized yet) and releases all engaged headsets during app shutdown
    /// so AirPods are never left stranded in Stereo HFP.
    pub(crate) fn shutdown_synchronously() {
        SHUTTING_DOWN.store(true, Ordering::Release);
        let Some(session) = SESSION.get() else {
            return;
        };
        session.clear_idle_waiter();
        session.engine.shutdown_synchronously();
    }
}
