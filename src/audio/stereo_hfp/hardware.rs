//! CoreAudio implementation of [`BluetoothAudioHardware`] targeting Apple's
//! `BTAudioHALPlugin.driver` on macOS 26+.

use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::Arc;

use block2::RcBlock;
use objc2_core_audio::{
    AudioObjectAddPropertyListenerBlock, AudioObjectGetPropertyData,
    AudioObjectGetPropertyDataSize, AudioObjectHasProperty, AudioObjectID,
    AudioObjectIsPropertySettable, AudioObjectPropertyAddress,
    AudioObjectRemovePropertyListenerBlock, AudioObjectSetPropertyData,
    kAudioDevicePropertyDeviceIsAlive, kAudioDevicePropertyDeviceIsRunningSomewhere,
    kAudioDevicePropertyNominalSampleRate, kAudioDevicePropertyStreams,
    kAudioDevicePropertyTransportType, kAudioDeviceTransportTypeBluetooth,
    kAudioDeviceTransportTypeBluetoothLE, kAudioHardwarePropertyTranslateUIDToDevice,
    kAudioObjectPropertyElementMain, kAudioObjectPropertyScopeGlobal,
    kAudioObjectPropertyScopeOutput, kAudioObjectSystemObject,
};
use objc2_core_foundation::{CFDictionary, CFNumber, CFString};

use super::{
    BLUETOOTH_FORMAT, BluetoothAudioHardware, CURRENT_AUDIO_PROFILE, FORMAT_DICT_KEY,
    ListenerToken, PropertyAddress, SCOPE_GLOBAL, SCOPE_OUTPUT, STEREO_HFP_ENABLED,
    STEREO_HFP_SUPPORTED, StereoHfpPair, VIRTUAL_MAIN_VOLUME, VOLUME_SCALAR,
};

/// `kAudioDevicePropertyRelatedDevices` (`'akin'`).
const RELATED_DEVICES: u32 = u32::from_be_bytes(*b"akin");
const BAD_DEVICE_ERROR: i32 = i32::from_be_bytes(*b"!dev");

pub(super) struct CoreAudioBluetoothHardware;

struct CoreAudioListener {
    object: AudioObjectID,
    address: AudioObjectPropertyAddress,
    block: RcBlock<dyn Fn(u32, NonNull<AudioObjectPropertyAddress>)>,
}

// SAFETY: `CoreAudioListener` is only accessed on `Drop` to unregister its
// listener block, and the block itself only holds an `Arc<dyn Fn() + Send + Sync>`.
unsafe impl Send for CoreAudioListener {}
unsafe impl Sync for CoreAudioListener {}

impl Drop for CoreAudioListener {
    fn drop(&mut self) {
        // SAFETY: Unregisters the exact listener block registered during creation.
        let _ = unsafe {
            AudioObjectRemovePropertyListenerBlock(
                self.object,
                NonNull::from(&self.address),
                None,
                RcBlock::as_ptr(&self.block),
            )
        };
    }
}

impl CoreAudioBluetoothHardware {
    pub(super) fn resolve_pair_for_input_uid(&self, input_uid: &str) -> Option<StereoHfpPair> {
        let input_id = translate_uid_to_device(input_uid)?;
        if !self.is_alive(input_id) {
            return None;
        }
        let output_id = self.find_paired_output_device(input_id, input_uid)?;
        Some(StereoHfpPair {
            output_id,
            input_id,
        })
    }

    fn find_paired_output_device(&self, input_id: u32, input_uid: &str) -> Option<u32> {
        // 1. Prefer CoreAudio's related-devices graph (`kAudioDevicePropertyRelatedDevices`).
        for related in related_devices(input_id) {
            if related != 0
                && related != input_id
                && is_bluetooth_transport(related)
                && stream_count(related, kAudioObjectPropertyScopeOutput) > 0
            {
                return Some(related);
            }
        }
        // 2. Fallback: swap ":input" suffix to ":output" on the Bluetooth device UID.
        if let Some(prefix) = input_uid.strip_suffix(":input") {
            let output_uid = format!("{prefix}:output");
            if let Some(candidate) = translate_uid_to_device(&output_uid)
                && stream_count(candidate, kAudioObjectPropertyScopeOutput) > 0
            {
                return Some(candidate);
            }
        }
        // 3. Unified device exposing both input and output streams on one AudioDeviceID.
        if stream_count(input_id, kAudioObjectPropertyScopeOutput) > 0 {
            return Some(input_id);
        }
        None
    }
}

impl BluetoothAudioHardware for CoreAudioBluetoothHardware {
    fn is_alive(&self, device_id: u32) -> bool {
        device_id != 0
            && read_u32(
                device_id,
                kAudioDevicePropertyDeviceIsAlive,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain,
            )
            .is_some_and(|alive| alive != 0)
    }

    fn is_running_somewhere(&self, device_id: u32) -> bool {
        device_id != 0
            && read_u32(
                device_id,
                kAudioDevicePropertyDeviceIsRunningSomewhere,
                kAudioObjectPropertyScopeGlobal,
                kAudioObjectPropertyElementMain,
            )
            .is_some_and(|running| running != 0)
    }

    fn is_input_running(&self, input_id: u32, unified_device: bool) -> bool {
        if input_id == 0 {
            return false;
        }
        if unified_device {
            return crate::microphone_activity::any_process_running_input_on(input_id)
                .unwrap_or_else(|| self.is_running_somewhere(input_id));
        }
        self.is_running_somewhere(input_id)
    }

    fn nominal_sample_rate(&self, device_id: u32) -> f64 {
        if device_id == 0 {
            return 0.0;
        }
        let mut address = AudioObjectPropertyAddress {
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain,
        };
        let mut rate = 0.0_f64;
        let mut size = size_of::<f64>() as u32;
        // SAFETY: `address`, `size`, and `rate` are valid initialized stack slots.
        let status = unsafe {
            AudioObjectGetPropertyData(
                device_id,
                NonNull::from(&mut address),
                0,
                std::ptr::null(),
                NonNull::from(&mut size),
                NonNull::from(&mut rate).cast::<c_void>(),
            )
        };
        if status == 0 && size as usize == size_of::<f64>() {
            rate
        } else {
            0.0
        }
    }

    fn stereo_hfp_supported(&self, device_id: u32) -> bool {
        device_id != 0
            && read_u32(
                device_id,
                STEREO_HFP_SUPPORTED,
                SCOPE_GLOBAL,
                kAudioObjectPropertyElementMain,
            ) == Some(1)
    }

    fn stereo_hfp_enabled(&self, device_id: u32) -> bool {
        device_id != 0
            && read_u32(
                device_id,
                STEREO_HFP_ENABLED,
                SCOPE_GLOBAL,
                kAudioObjectPropertyElementMain,
            ) == Some(1)
    }

    fn is_format_settable(&self, device_id: u32) -> bool {
        if device_id == 0 {
            return false;
        }
        is_property_settable(
            device_id,
            BLUETOOTH_FORMAT,
            SCOPE_GLOBAL,
            kAudioObjectPropertyElementMain,
        )
    }

    fn current_audio_profile(&self, device_id: u32) -> Option<u32> {
        if device_id == 0 {
            return None;
        }
        read_u32(
            device_id,
            CURRENT_AUDIO_PROFILE,
            SCOPE_GLOBAL,
            kAudioObjectPropertyElementMain,
        )
    }

    fn set_bluetooth_format(&self, device_id: u32, format: u32) -> i32 {
        if device_id == 0 {
            return BAD_DEVICE_ERROR;
        }
        let mut address = AudioObjectPropertyAddress {
            mSelector: BLUETOOTH_FORMAT,
            mScope: SCOPE_GLOBAL,
            mElement: kAudioObjectPropertyElementMain,
        };
        let key = CFString::from_static_str(FORMAT_DICT_KEY);
        let value = CFNumber::new_i32(format as i32);
        let dict = CFDictionary::from_slices(&[&*key], &[&*value]);
        let dict_ptr: *const CFDictionary<CFString, CFNumber> = &*dict;
        // SAFETY: `dict` stays alive for the entire call; CoreAudio reads a
        // pointer-sized `CFDictionaryRef` from `inData`.
        let status = unsafe {
            AudioObjectSetPropertyData(
                device_id,
                NonNull::from(&mut address),
                0,
                std::ptr::null(),
                size_of::<*const CFDictionary<CFString, CFNumber>>() as u32,
                NonNull::from(&dict_ptr).cast::<c_void>(),
            )
        };
        if status != 0 {
            tracing::warn!(
                device_id,
                format,
                status,
                "StereoHFP: set btfo failed on Bluetooth output"
            );
        } else {
            tracing::debug!(device_id, format, "StereoHFP: set btfo on Bluetooth output");
        }
        status
    }

    fn get_virtual_main_volume(&self, device_id: u32) -> Option<f32> {
        if device_id == 0 {
            return None;
        }
        if let Some(vol) = read_f32(
            device_id,
            VIRTUAL_MAIN_VOLUME,
            SCOPE_OUTPUT,
            kAudioObjectPropertyElementMain,
        ) {
            return Some(vol);
        }
        if let Some(main) = self.get_channel_volume(device_id, kAudioObjectPropertyElementMain) {
            return Some(main);
        }
        let left = self.get_channel_volume(device_id, 1)?;
        let right = self.get_channel_volume(device_id, 2)?;
        Some((left + right) * 0.5)
    }

    fn has_settable_volume(&self, device_id: u32, element: u32) -> bool {
        device_id != 0 && is_property_settable(device_id, VOLUME_SCALAR, SCOPE_OUTPUT, element)
    }

    fn get_channel_volume(&self, device_id: u32, element: u32) -> Option<f32> {
        if device_id == 0 {
            return None;
        }
        read_f32(device_id, VOLUME_SCALAR, SCOPE_OUTPUT, element)
    }

    fn set_channel_volume(&self, device_id: u32, element: u32, volume: f32) -> i32 {
        if device_id == 0 {
            return BAD_DEVICE_ERROR;
        }
        write_f32(
            device_id,
            VOLUME_SCALAR,
            SCOPE_OUTPUT,
            element,
            volume.clamp(0.0, 1.0),
        )
    }

    fn set_virtual_main_volume(&self, device_id: u32, volume: f32) -> i32 {
        if device_id == 0 {
            return BAD_DEVICE_ERROR;
        }
        write_f32(
            device_id,
            VIRTUAL_MAIN_VOLUME,
            SCOPE_OUTPUT,
            kAudioObjectPropertyElementMain,
            volume.clamp(0.0, 1.0),
        )
    }

    fn add_property_listener(
        &self,
        object_id: u32,
        address: PropertyAddress,
        callback: Arc<dyn Fn() + Send + Sync>,
    ) -> Option<ListenerToken> {
        if object_id == 0 {
            return None;
        }
        let addr = AudioObjectPropertyAddress {
            mSelector: address.selector,
            mScope: address.scope,
            mElement: address.element,
        };
        let block = RcBlock::new(
            move |_count: u32, _addresses: NonNull<AudioObjectPropertyAddress>| {
                callback();
            },
        );
        // SAFETY: `addr` is valid for the call; CoreAudio copies and retains
        // `block` until `CoreAudioListener::drop` removes it.
        let status = unsafe {
            AudioObjectAddPropertyListenerBlock(
                object_id,
                NonNull::from(&addr),
                None,
                RcBlock::as_ptr(&block),
            )
        };
        if status != 0 {
            return None;
        }
        Some(ListenerToken::new(CoreAudioListener {
            object: object_id,
            address: addr,
            block,
        }))
    }
}

fn translate_uid_to_device(uid: &str) -> Option<u32> {
    let cf_uid = CFString::from_str(uid);
    let uid_ref: *const CFString = &*cf_uid;
    let mut address = AudioObjectPropertyAddress {
        mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut device_id = 0_u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: `uid_ref` points to a live `CFString` for the call duration.
    let status = unsafe {
        AudioObjectGetPropertyData(
            kAudioObjectSystemObject as AudioObjectID,
            NonNull::from(&mut address),
            size_of::<*const CFString>() as u32,
            NonNull::from(&uid_ref).as_ptr().cast::<c_void>(),
            NonNull::from(&mut size),
            NonNull::from(&mut device_id).cast::<c_void>(),
        )
    };
    (status == 0 && size as usize == size_of::<u32>() && device_id != 0).then_some(device_id)
}

fn is_bluetooth_transport(device_id: u32) -> bool {
    matches!(
        read_u32(
            device_id,
            kAudioDevicePropertyTransportType,
            kAudioObjectPropertyScopeGlobal,
            kAudioObjectPropertyElementMain,
        ),
        Some(kind)
            if kind == kAudioDeviceTransportTypeBluetooth
                || kind == kAudioDeviceTransportTypeBluetoothLE
    )
}

pub(super) fn stream_count(device_id: u32, scope: u32) -> usize {
    if device_id == 0 {
        return 0;
    }
    let mut address = AudioObjectPropertyAddress {
        mSelector: kAudioDevicePropertyStreams,
        mScope: scope,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut size = 0_u32;
    // SAFETY: Stack pointers are valid and properly aligned.
    let status = unsafe {
        AudioObjectGetPropertyDataSize(
            device_id,
            NonNull::from(&mut address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
        )
    };
    if status != 0 {
        return 0;
    }
    size as usize / size_of::<u32>()
}

fn related_devices(device_id: u32) -> Vec<u32> {
    if device_id == 0 {
        return Vec::new();
    }
    let mut address = AudioObjectPropertyAddress {
        mSelector: RELATED_DEVICES,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain,
    };
    let mut size = 0_u32;
    // SAFETY: Querying byte size of related-devices array.
    let status = unsafe {
        AudioObjectGetPropertyDataSize(
            device_id,
            NonNull::from(&mut address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
        )
    };
    if status != 0 || size == 0 || !(size as usize).is_multiple_of(size_of::<u32>()) {
        return Vec::new();
    }
    let mut devices = vec![0_u32; size as usize / size_of::<u32>()];
    let Some(out_ptr) = NonNull::new(devices.as_mut_ptr()) else {
        return Vec::new();
    };
    // SAFETY: `devices` has `size` writable bytes.
    let status = unsafe {
        AudioObjectGetPropertyData(
            device_id,
            NonNull::from(&mut address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            out_ptr.cast::<c_void>(),
        )
    };
    if status != 0 {
        return Vec::new();
    }
    devices.truncate(size as usize / size_of::<u32>());
    devices
}

fn read_u32(object_id: u32, selector: u32, scope: u32, element: u32) -> Option<u32> {
    let mut address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: element,
    };
    let mut value = 0_u32;
    let mut size = size_of::<u32>() as u32;
    // SAFETY: Stack pointers are valid and properly aligned.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object_id,
            NonNull::from(&mut address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut value).cast::<c_void>(),
        )
    };
    (status == 0 && size as usize == size_of::<u32>()).then_some(value)
}

fn read_f32(object_id: u32, selector: u32, scope: u32, element: u32) -> Option<f32> {
    let mut address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: element,
    };
    // SAFETY: Checking property existence before reading.
    if !unsafe { AudioObjectHasProperty(object_id, NonNull::from(&mut address)) } {
        return None;
    }
    let mut value = 0.0_f32;
    let mut size = size_of::<f32>() as u32;
    // SAFETY: Stack pointers are valid and properly aligned.
    let status = unsafe {
        AudioObjectGetPropertyData(
            object_id,
            NonNull::from(&mut address),
            0,
            std::ptr::null(),
            NonNull::from(&mut size),
            NonNull::from(&mut value).cast::<c_void>(),
        )
    };
    (status == 0 && size as usize == size_of::<f32>() && value.is_finite()).then_some(value)
}

fn write_f32(object_id: u32, selector: u32, scope: u32, element: u32, value: f32) -> i32 {
    let mut address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: element,
    };
    let mut val = value;
    // SAFETY: Stack pointers are valid and properly aligned.
    unsafe {
        AudioObjectSetPropertyData(
            object_id,
            NonNull::from(&mut address),
            0,
            std::ptr::null(),
            size_of::<f32>() as u32,
            NonNull::from(&mut val).cast::<c_void>(),
        )
    }
}

fn is_property_settable(object_id: u32, selector: u32, scope: u32, element: u32) -> bool {
    let mut address = AudioObjectPropertyAddress {
        mSelector: selector,
        mScope: scope,
        mElement: element,
    };
    // SAFETY: Checking property existence before querying settability.
    if !unsafe { AudioObjectHasProperty(object_id, NonNull::from(&mut address)) } {
        return false;
    }
    let mut settable = 0_u8;
    // SAFETY: `settable` is a valid `Boolean` (`u8`) out-pointer.
    unsafe {
        AudioObjectIsPropertySettable(
            object_id,
            NonNull::from(&mut address),
            NonNull::from(&mut settable),
        ) == 0
            && settable != 0
    }
}
