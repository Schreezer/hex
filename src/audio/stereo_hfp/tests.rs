use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use super::engine::{HighStereoEngageOutcome, HighStereoTimingConfig, HighStereoTransitionEngine};
use super::volume::{StereoHfpTransitionConfig, StereoHfpVolumeController, SystemAudioVolume};
use super::{
    BluetoothAudioHardware, BluetoothAudioProfile, FORMAT_A2DP, FORMAT_STEREO_HFP, ListenerToken,
    OutputSuppressionCoordinator, PropertyAddress,
};

const OUTPUT_A: u32 = 100;
const INPUT_A: u32 = 101;
const OUTPUT_B: u32 = 200;
const INPUT_B: u32 = 201;

struct HeadsetState {
    alive: bool,
    output_running: bool,
    input_running: bool,
    profile: u32,
    sample_rate: f64,
    cached_hfp_volume: f32,
    left_volume: f32,
    right_volume: f32,
    virtual_volume: f32,
    ignore_btfo_enable: bool,
    ignore_btfo_disable: bool,
    fail_btfo_disable: bool,
    a2dp_volume_after_disable: Option<f32>,
    fail_right_channel: bool,
    flip_profile_after_left_write: bool,
    btfo_writes: Vec<u32>,
    btfo_ignored_while_input_running: usize,
}

impl HeadsetState {
    fn a2dp(initial_volume: f32) -> Self {
        Self {
            alive: true,
            output_running: false,
            input_running: false,
            profile: BluetoothAudioProfile::A2dp.raw(),
            sample_rate: 48_000.0,
            cached_hfp_volume: 0.72,
            left_volume: initial_volume,
            right_volume: initial_volume,
            virtual_volume: initial_volume,
            ignore_btfo_enable: false,
            ignore_btfo_disable: false,
            fail_btfo_disable: false,
            a2dp_volume_after_disable: None,
            fail_right_channel: false,
            flip_profile_after_left_write: false,
            btfo_writes: Vec::new(),
            btfo_ignored_while_input_running: 0,
        }
    }
}

type ListenerCallback = Arc<dyn Fn() + Send + Sync>;

struct MultiHeadsetHardware {
    headsets: Mutex<HashMap<u32, HeadsetState>>,
    input_to_output: HashMap<u32, u32>,
    listeners: Mutex<HashMap<u32, Vec<ListenerCallback>>>,
}

impl MultiHeadsetHardware {
    fn new(pairs: &[(u32, u32, f32)]) -> Arc<Self> {
        let mut headsets = HashMap::new();
        let mut input_to_output = HashMap::new();
        for &(out_id, in_id, vol) in pairs {
            headsets.insert(out_id, HeadsetState::a2dp(vol));
            input_to_output.insert(in_id, out_id);
        }
        Arc::new(Self {
            headsets: Mutex::new(headsets),
            input_to_output,
            listeners: Mutex::new(HashMap::new()),
        })
    }

    fn with_headset<R>(&self, output_id: u32, f: impl FnOnce(&mut HeadsetState) -> R) -> R {
        let mut map = self.headsets.lock().unwrap();
        f(map.get_mut(&output_id).expect("unknown output_id"))
    }

    fn notify(&self, object_id: u32) {
        let callbacks = self
            .listeners
            .lock()
            .unwrap()
            .get(&object_id)
            .cloned()
            .unwrap_or_default();
        for cb in callbacks {
            cb();
        }
    }
}

impl BluetoothAudioHardware for MultiHeadsetHardware {
    fn is_alive(&self, device_id: u32) -> bool {
        self.headsets
            .lock()
            .unwrap()
            .get(&device_id)
            .is_some_and(|h| h.alive)
    }

    fn is_running_somewhere(&self, device_id: u32) -> bool {
        let map = self.headsets.lock().unwrap();
        if let Some(h) = map.get(&device_id) {
            return h.output_running;
        }
        if let Some(&out_id) = self.input_to_output.get(&device_id)
            && let Some(h) = map.get(&out_id)
        {
            return h.input_running;
        }
        false
    }

    fn is_input_running(&self, input_id: u32, unified_device: bool) -> bool {
        let map = self.headsets.lock().unwrap();
        if unified_device {
            return map.get(&input_id).is_some_and(|h| h.input_running);
        }
        if let Some(&out_id) = self.input_to_output.get(&input_id)
            && let Some(h) = map.get(&out_id)
        {
            return h.input_running;
        }
        false
    }

    fn nominal_sample_rate(&self, device_id: u32) -> f64 {
        self.headsets
            .lock()
            .unwrap()
            .get(&device_id)
            .map_or(0.0, |h| h.sample_rate)
    }

    fn stereo_hfp_supported(&self, device_id: u32) -> bool {
        self.is_alive(device_id)
    }

    fn stereo_hfp_enabled(&self, device_id: u32) -> bool {
        self.is_alive(device_id)
    }

    fn is_format_settable(&self, device_id: u32) -> bool {
        self.is_alive(device_id)
    }

    fn current_audio_profile(&self, device_id: u32) -> Option<u32> {
        self.headsets
            .lock()
            .unwrap()
            .get(&device_id)
            .map(|h| h.profile)
    }

    fn set_bluetooth_format(&self, device_id: u32, format: u32) -> i32 {
        {
            let mut map = self.headsets.lock().unwrap();
            let Some(h) = map.get_mut(&device_id) else {
                return -1;
            };
            h.btfo_writes.push(format);
            if format == FORMAT_STEREO_HFP {
                if h.ignore_btfo_enable || h.profile == BluetoothAudioProfile::Sco.raw() {
                    return 0;
                }
                h.profile = BluetoothAudioProfile::Sco.raw();
                h.sample_rate = if h.output_running { 24_000.0 } else { 48_000.0 };
                let cached = h.cached_hfp_volume;
                h.left_volume = cached;
                h.right_volume = cached;
                h.virtual_volume = cached;
            } else if format == FORMAT_A2DP {
                if h.input_running {
                    h.btfo_ignored_while_input_running += 1;
                    return 0;
                }
                if h.fail_btfo_disable {
                    return -2;
                }
                if h.ignore_btfo_disable {
                    return 0;
                }
                h.profile = BluetoothAudioProfile::A2dp.raw();
                h.sample_rate = 48_000.0;
                if let Some(level) = h.a2dp_volume_after_disable {
                    h.left_volume = level;
                    h.right_volume = level;
                    h.virtual_volume = level;
                }
            }
        }
        self.notify(device_id);
        0
    }

    fn get_virtual_main_volume(&self, device_id: u32) -> Option<f32> {
        self.headsets
            .lock()
            .unwrap()
            .get(&device_id)
            .map(|h| h.virtual_volume)
    }

    fn has_settable_volume(&self, _device_id: u32, element: u32) -> bool {
        matches!(element, 1 | 2)
    }

    fn get_channel_volume(&self, device_id: u32, element: u32) -> Option<f32> {
        let map = self.headsets.lock().unwrap();
        let h = map.get(&device_id)?;
        match element {
            1 => Some(h.left_volume),
            2 => Some(h.right_volume),
            _ => None,
        }
    }

    fn set_channel_volume(&self, device_id: u32, element: u32, volume: f32) -> i32 {
        let mut map = self.headsets.lock().unwrap();
        let Some(h) = map.get_mut(&device_id) else {
            return -1;
        };
        match element {
            1 => {
                h.left_volume = volume;
                if h.flip_profile_after_left_write {
                    h.profile = BluetoothAudioProfile::A2dp.raw();
                }
            }
            2 => {
                if h.fail_right_channel {
                    return -1;
                }
                h.right_volume = volume;
                h.virtual_volume = (h.left_volume + h.right_volume) * 0.5;
            }
            _ => return -1,
        }
        0
    }

    fn set_virtual_main_volume(&self, device_id: u32, volume: f32) -> i32 {
        let mut map = self.headsets.lock().unwrap();
        let Some(h) = map.get_mut(&device_id) else {
            return -1;
        };
        h.virtual_volume = volume;
        h.left_volume = volume;
        h.right_volume = volume;
        0
    }

    fn add_property_listener(
        &self,
        object_id: u32,
        _address: PropertyAddress,
        callback: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<ListenerToken> {
        self.listeners
            .lock()
            .unwrap()
            .entry(object_id)
            .or_default()
            .push(callback);
        Some(ListenerToken::new(()))
    }
}

struct TestSuppression {
    suppressed: Mutex<HashMap<u32, bool>>,
}

impl TestSuppression {
    fn none() -> Arc<Self> {
        Arc::new(Self {
            suppressed: Mutex::new(HashMap::new()),
        })
    }

    fn set(&self, output_id: u32, on: bool) {
        self.suppressed.lock().unwrap().insert(output_id, on);
    }
}

impl OutputSuppressionCoordinator for TestSuppression {
    fn is_suppressed(&self, output_id: u32) -> bool {
        self.suppressed
            .lock()
            .unwrap()
            .get(&output_id)
            .copied()
            .unwrap_or(false)
    }

    fn with_unsuppressed(&self, output_id: u32, write: &mut dyn FnMut() -> bool) -> bool {
        let guard = self.suppressed.lock().unwrap();
        if guard.get(&output_id).copied().unwrap_or(false) {
            return false;
        }
        write()
    }
}

fn fast_timing() -> HighStereoTimingConfig {
    HighStereoTimingConfig {
        input_idle_poll_interval: Duration::from_millis(2),
        input_idle_timeout: Duration::from_millis(20),
        post_input_idle_settle: Duration::ZERO,
        a2dp_poll_interval: Duration::from_millis(2),
        a2dp_wait_timeout: Duration::from_millis(30),
        a2dp_volume_restore_poll_interval: Duration::from_millis(2),
        a2dp_volume_restore_timeout: Duration::from_millis(20),
        sco_poll_interval: Duration::from_millis(2),
        sco_wait_timeout: Duration::from_millis(30),
        post_sco_settle: Duration::ZERO,
        deferred_release_retry_interval: Duration::from_millis(25),
        unified_input_poll_interval: Duration::from_millis(15),
    }
}

fn fast_volume_config() -> StereoHfpTransitionConfig {
    StereoHfpTransitionConfig {
        fade_out_duration: Duration::from_millis(4),
        fade_out_steps: 2,
        fade_out_max_duration: Duration::from_millis(40),
        post_fade_out_settle: Duration::ZERO,
        entry_settle_delay: Duration::from_millis(5),
        volume_sync_interval: Duration::from_millis(5),
        volume_sync_timeout: Duration::from_millis(60),
        rebalance_check_delays: vec![Duration::from_millis(5)],
        idle_entry_reassert_delays: vec![Duration::from_millis(5)],
        idle_entry_spike_window: Duration::from_millis(20),
        stale_sco_volume_ceiling: 0.06,
    }
}

fn build_engine(
    hw: Arc<MultiHeadsetHardware>,
    suppression: Arc<TestSuppression>,
) -> HighStereoTransitionEngine {
    let volume = Arc::new(StereoHfpVolumeController::new(
        hw.clone(),
        fast_volume_config(),
        suppression,
    ));
    HighStereoTransitionEngine::new(hw, volume, fast_timing())
}

#[test]
fn engage_while_output_idle_upgrades_to_48khz_and_restores_centered_volume() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.64)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged {
            sample_rate: 48_000.0
        }
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP]);
        assert_eq!(h.profile, BluetoothAudioProfile::Sco.raw());
        assert!((h.left_volume - 0.64).abs() < 0.005);
        assert!((h.right_volume - 0.64).abs() < 0.005);
    });
}

#[test]
fn multi_headset_ownership_and_generations_are_independent() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.4), (OUTPUT_B, INPUT_B, 0.8)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    assert!(matches!(
        engine.engage_sync(OUTPUT_B, INPUT_B),
        HighStereoEngageOutcome::Engaged { .. }
    ));

    // Releasing A must send btfo=0 for A without disturbing B.
    engine.release_lease_sync(OUTPUT_A, "release A");
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP, FORMAT_A2DP]);
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
    });
    hw.with_headset(OUTPUT_B, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP]);
        assert_eq!(h.profile, BluetoothAudioProfile::Sco.raw());
    });

    // Shutdown releases B and rejects any subsequent engages.
    engine.shutdown_synchronously();
    hw.with_headset(OUTPUT_B, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP, FORMAT_A2DP]);
    });
    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Cancelled
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(
            h.btfo_writes,
            vec![FORMAT_STEREO_HFP, FORMAT_A2DP],
            "engages after shutdown must never write btfo=1"
        );
    });
}

#[test]
fn busy_input_defers_release_waits_for_a2dp_and_keeps_in_flight_balanced() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.65)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    hw.with_headset(OUTPUT_A, |h| {
        h.output_running = true;
        h.input_running = true;
    });

    engine.release_lease_sync(OUTPUT_A, "input held by other app");
    let resumed = Arc::new(AtomicBool::new(false));
    let resumed_flag = resumed.clone();
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    engine.after_release_for_then(
        OUTPUT_A,
        Duration::from_secs(1),
        Box::new(move || {
            resumed_flag.store(true, Ordering::Release);
            let _ = done_tx.send(());
        }),
    );

    // Must not fire before release actually reaches A2DP.
    thread::sleep(Duration::from_millis(15));
    assert!(
        !resumed.load(Ordering::Acquire),
        "media resume waiter must wait while release is still deferred in SCO"
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP]);
        assert!((h.left_volume - 0.65).abs() < 0.01);
    });

    // Once input becomes idle, listener retry finishes btfo=0 and fires waiter.
    hw.with_headset(OUTPUT_A, |h| h.input_running = false);
    hw.notify(INPUT_A);
    done_rx.recv_timeout(Duration::from_secs(1)).unwrap();

    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP, FORMAT_A2DP]);
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
    });
    // Wait briefly for the worker to decrement in_flight after finishing retry.
    thread::sleep(Duration::from_millis(15));
    assert_eq!(
        engine.in_flight_count(),
        0,
        "listener-triggered retries must keep in_flight accounting balanced"
    );
}

#[test]
fn after_release_waiter_fires_at_bounded_deadline_if_input_stays_busy() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.65)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    hw.with_headset(OUTPUT_A, |h| {
        h.output_running = true;
        h.input_running = true;
    });
    engine.release_lease_sync(OUTPUT_A, "stuck input");

    let (done_tx, done_rx) = mpsc::sync_channel(1);
    engine.after_release_for_then(
        OUTPUT_A,
        Duration::from_millis(40),
        Box::new(move || {
            let _ = done_tx.send(());
        }),
    );
    done_rx
        .recv_timeout(Duration::from_millis(300))
        .expect("bounded deadline must fire even if input stays held");

    // Ordinary lease drop after begin_shutdown() (e.g. joining audio owner
    // during quit) must also skip fading playing audio to zero.
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.75)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());
    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    thread::sleep(Duration::from_millis(35));
    hw.with_headset(OUTPUT_A, |h| h.output_running = true);
    engine.begin_shutdown();
    engine.release_lease_sync(OUTPUT_A, "owner drop during quit");
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
        assert!(
            (h.left_volume - 0.75).abs() < 0.02 && (h.right_volume - 0.75).abs() < 0.02,
            "ordinary release during quit must not fade playing audio to zero, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });
}

#[test]
fn fade_out_on_release_restores_saved_a2dp_volume_if_zero_survives_profile_switch() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.7)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    thread::sleep(Duration::from_millis(35));
    hw.with_headset(OUTPUT_A, |h| h.output_running = true);

    // Release fades SCO -> 0.0 before btfo=0; our test backend keeps 0.0 across
    // SCO -> A2DP, so complete_release must restore 0.7 on A2DP.
    engine.release_lease_sync(OUTPUT_A, "playing release");
    thread::sleep(Duration::from_millis(30));

    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
        assert!(
            (h.left_volume - 0.7).abs() < 0.02 && (h.right_volume - 0.7).abs() < 0.02,
            "saved A2DP volume 0.7 must be restored if fade-to-zero survived handoff, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });

    // Asymmetric L/R balance round trip: fade-to-zero surviving SCO -> A2DP
    // restores the original channel pair instead of flattening both channels.
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.left_volume = 0.30;
        h.right_volume = 0.80;
        h.virtual_volume = 0.55;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());
    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    thread::sleep(Duration::from_millis(35));
    hw.with_headset(OUTPUT_A, |h| h.output_running = true);
    engine.release_lease_sync(OUTPUT_A, "asymmetric playing release");
    thread::sleep(Duration::from_millis(30));
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
        assert!(
            (h.left_volume - 0.30).abs() < 0.02 && (h.right_volume - 0.80).abs() < 0.02,
            "asymmetric A2DP balance (0.30, 0.80) must survive fade recovery, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });

    // Unified device: another app holding input past MAX_PENDING_RELEASE_RETRIES
    // while playback continues still releases once input stops via low-frequency poll.
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, OUTPUT_A, 0.6)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());
    assert!(matches!(
        engine.engage_sync(OUTPUT_A, OUTPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    hw.with_headset(OUTPUT_A, |h| {
        h.output_running = true;
        h.input_running = true;
    });
    engine.release_lease_sync(OUTPUT_A, "unified busy input");
    // Hold input well past the finite retry budget (3 * (25ms + 20ms) = 135ms)
    // without any HAL notification.
    thread::sleep(Duration::from_millis(220));
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::Sco.raw());
        h.input_running = false;
    });
    // Playback stays true (no IsRunningSomewhere transition), yet poll releases it.
    let deadline = std::time::Instant::now() + Duration::from_millis(300);
    while hw.with_headset(OUTPUT_A, |h| h.profile) != BluetoothAudioProfile::A2dp.raw()
        && std::time::Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(10));
    }
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(
            h.profile,
            BluetoothAudioProfile::A2dp.raw(),
            "unified headset must release back to A2DP once input stops even while playback continues"
        );
    });
}

#[test]
fn ignored_btfo_zero_restores_pre_fade_sco_volume_and_retains_ownership_for_quit() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.left_volume = 0.30;
        h.right_volume = 0.80;
        h.virtual_volume = 0.55;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    thread::sleep(Duration::from_millis(35));
    // User manually adjusts SCO volume to centered 0.70 before release fails.
    hw.with_headset(OUTPUT_A, |h| {
        h.left_volume = 0.70;
        h.right_volume = 0.70;
        h.virtual_volume = 0.70;
        h.output_running = true;
        h.ignore_btfo_disable = true;
    });

    engine.release_lease_sync(OUTPUT_A, "ignored btfo=0");
    // Wait for all immediate pending-release retries to finish while btfo=0
    // remains ignored so the assertion doesn't race an in-progress retry fade.
    let settle_deadline = std::time::Instant::now() + Duration::from_millis(500);
    while engine.in_flight_count() > 0 && std::time::Instant::now() < settle_deadline {
        thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(
        engine.in_flight_count(),
        0,
        "pending release retries should settle once retry budget is exhausted"
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::Sco.raw());
        assert!(
            (h.left_volume - 0.70).abs() < 0.02 && (h.right_volume - 0.70).abs() < 0.02,
            "failed release must restore user's pre-fade SCO volume 0.70, not old A2DP (0.30, 0.80), got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });

    hw.with_headset(OUTPUT_A, |h| h.ignore_btfo_disable = false);
    engine.shutdown_synchronously();
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
    });
}

#[test]
fn muted_headset_preserves_zero_volume_instead_of_inheriting_loud_cached_sco() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.0)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    hw.with_headset(OUTPUT_A, |h| {
        assert!(
            h.left_volume < 0.01 && h.right_volume < 0.01,
            "muted A2DP headset must stay muted on SCO instead of inheriting cached 0.72, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });

    // Intentional non-centered L/R balance on A2DP is preserved across SCO entry.
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.left_volume = 0.30;
        h.right_volume = 0.80;
        h.virtual_volume = 0.55;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());
    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    hw.with_headset(OUTPUT_A, |h| {
        assert!(
            (h.left_volume - 0.30).abs() < 0.01 && (h.right_volume - 0.80).abs() < 0.01,
            "intentional L/R balance (0.30, 0.80) must survive SCO entry, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });
}

#[test]
fn sco_timeout_releases_btfo_and_never_returns_engaged() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| h.ignore_btfo_enable = true);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::ScoTimeout
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP, FORMAT_A2DP]);
    });
}

#[test]
fn engage_attempts_upgrade_while_output_is_playing() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| h.output_running = true);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    // Playing output used to skip `btfo = 1`, which let macOS drop the
    // headset into 24 kHz on its own when the mic opened; the upgrade is
    // attempted now so the transition runs under Hex's volume handoff.
    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged {
            sample_rate: 24_000.0
        }
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_STEREO_HFP]);
    });
}

#[test]
fn engage_waits_for_a2dp_while_another_app_holds_the_mic() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.input_running = true;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::WaitingForA2dp
    );
    hw.with_headset(OUTPUT_A, |h| assert!(h.btfo_writes.is_empty()));
}

#[test]
fn engage_releases_a_stale_idle_sco_before_upgrading() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.sample_rate = 24_000.0;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged {
            sample_rate: 48_000.0
        }
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(
            h.btfo_writes,
            vec![FORMAT_A2DP, FORMAT_STEREO_HFP],
            "a stale idle SCO must return to A2DP before btfo=1 can upgrade it"
        );
    });
}

#[test]
fn stale_sco_recovery_keeps_saved_a2dp_volume_over_raised_sco_level() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.4375)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    engine.release_lease_sync(OUTPUT_A, "settle saved A2DP volume");
    thread::sleep(Duration::from_millis(35));

    // macOS raised the SCO level to 0.5 before the link went stale.
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.sample_rate = 24_000.0;
        h.left_volume = 0.5;
        h.right_volume = 0.5;
        h.virtual_volume = 0.5;
    });

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged {
            sample_rate: 48_000.0
        }
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert!(
            (h.left_volume - 0.4375).abs() < 0.02 && (h.right_volume - 0.4375).abs() < 0.02,
            "recovery must reassert the saved A2DP level, not the raised SCO 0.5, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });
}

#[test]
fn stale_sco_recovery_takes_a_newer_a2dp_level_restored_by_macos() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.4375)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    engine.release_lease_sync(OUTPUT_A, "settle saved A2DP volume");
    thread::sleep(Duration::from_millis(35));

    // The user raised A2DP to 0.8 while listening on their own; a call left a
    // stale SCO whose raised level reads 0.85, and macOS restores 0.8 on
    // btfo=0. The restored level must replace the older saved 0.4375.
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.sample_rate = 24_000.0;
        h.left_volume = 0.85;
        h.right_volume = 0.85;
        h.virtual_volume = 0.85;
        h.a2dp_volume_after_disable = Some(0.8);
    });

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged {
            sample_rate: 48_000.0
        }
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert!(
            (h.left_volume - 0.8).abs() < 0.02 && (h.right_volume - 0.8).abs() < 0.02,
            "recovery must prefer the A2DP level macOS restored over a stale saved one, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });
}

#[test]
fn stale_sco_on_unified_device_recovers_while_playback_continues() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, OUTPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.sample_rate = 24_000.0;
        h.output_running = true;
        h.input_running = false;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());

    // Playback on the unified device must not read as input activity.
    assert_eq!(
        engine.engage_sync(OUTPUT_A, OUTPUT_A),
        HighStereoEngageOutcome::Engaged {
            sample_rate: 24_000.0
        }
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(
            h.btfo_writes,
            vec![FORMAT_A2DP, FORMAT_STEREO_HFP],
            "unified-device playback should not block stale SCO recovery"
        );
    });
}

#[test]
fn stale_sco_that_stays_in_sco_reports_waiting_for_a2dp() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.sample_rate = 24_000.0;
        h.ignore_btfo_disable = true;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::WaitingForA2dp
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_A2DP]);
    });
}

#[test]
fn stale_sco_release_error_reports_waiting_for_a2dp_instead_of_failing_the_open() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.sample_rate = 24_000.0;
        h.fail_btfo_disable = true;
    });
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert_eq!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::WaitingForA2dp
    );
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.btfo_writes, vec![FORMAT_A2DP]);
    });
}

#[test]
fn hex_mute_or_duck_during_entry_spike_window_is_never_overwritten_by_reassert() {
    let suppression = TestSuppression::none();
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.8)]);
    let engine = build_engine(hw.clone(), suppression.clone());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));

    suppression.set(OUTPUT_A, true);
    hw.with_headset(OUTPUT_A, |h| {
        h.left_volume = 0.0;
        h.right_volume = 0.0;
        h.virtual_volume = 0.0;
    });
    hw.notify(OUTPUT_A);
    thread::sleep(Duration::from_millis(35));

    hw.with_headset(OUTPUT_A, |h| {
        assert!(
            h.left_volume < 0.01 && h.right_volume < 0.01,
            "entry reassertion must not unmute Hex's recording suppression, got L={} R={}",
            h.left_volume,
            h.right_volume
        );
    });
}

#[test]
fn system_audio_volume_rolls_back_and_rebalances_lr_drift() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    hw.with_headset(OUTPUT_A, |h| {
        h.profile = BluetoothAudioProfile::Sco.raw();
        h.fail_right_channel = true;
    });
    assert!(!SystemAudioVolume::set_output_volume(
        hw.as_ref(),
        OUTPUT_A,
        0.8,
        Some(BluetoothAudioProfile::Sco.raw()),
    ));
    hw.with_headset(OUTPUT_A, |h| {
        assert!((h.left_volume - 0.5).abs() < 0.001);
        h.fail_right_channel = false;
        h.left_volume = 0.25;
        h.right_volume = 0.75;
    });
    assert!(SystemAudioVolume::rebalance_if_drifted(
        hw.as_ref(),
        OUTPUT_A,
        Some(BluetoothAudioProfile::Sco.raw()),
        Some(0.6),
    ));
    hw.with_headset(OUTPUT_A, |h| {
        assert!((h.left_volume - 0.6).abs() < 0.001);
        assert!((h.right_volume - 0.6).abs() < 0.001);
    });
}

#[test]
fn manual_hfp_volume_change_syncs_back_to_a2dp_and_forget_skips_btfo() {
    let hw = MultiHeadsetHardware::new(&[(OUTPUT_A, INPUT_A, 0.5)]);
    let engine = build_engine(hw.clone(), TestSuppression::none());

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    thread::sleep(Duration::from_millis(40));
    hw.with_headset(OUTPUT_A, |h| {
        h.left_volume = 0.85;
        h.right_volume = 0.85;
        h.virtual_volume = 0.85;
    });
    engine.release_lease_sync(OUTPUT_A, "manual volume sync");
    thread::sleep(Duration::from_millis(30));
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(h.profile, BluetoothAudioProfile::A2dp.raw());
        assert!((h.left_volume - 0.85).abs() < 0.01);
        assert!((h.right_volume - 0.85).abs() < 0.01);
    });

    assert!(matches!(
        engine.engage_sync(OUTPUT_A, INPUT_A),
        HighStereoEngageOutcome::Engaged { .. }
    ));
    hw.with_headset(OUTPUT_A, |h| h.alive = false);
    engine.forget_sync(OUTPUT_A);
    hw.with_headset(OUTPUT_A, |h| {
        assert_eq!(
            h.btfo_writes,
            vec![FORMAT_STEREO_HFP, FORMAT_A2DP, FORMAT_STEREO_HFP]
        );
    });
}
