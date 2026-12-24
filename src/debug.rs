use lye::vk::{self};
use std::{ffi::{CStr, CString, c_void}, str::FromStr};

pub unsafe fn create_debug_messenger_create_info() -> vk::DebugUtilsMessengerCreateInfoEXT<'static>
{
    vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::INFO,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
        )
        .pfn_user_callback(Some(debug_callback))
}

pub unsafe fn set_object_name<T: lye::vk::Handle, S: AsRef<str>>(obj: T, debug_marker: &DebugMarker, name: S) {
    if let Some(debug_marker) = debug_marker {
        let string = CString::from_str(name.as_ref()).unwrap();

        let marker = vk::DebugUtilsObjectNameInfoEXT::default()
            .object_handle(obj)
            .object_name(string.as_c_str());
        debug_marker.set_debug_utils_object_name(&marker).unwrap();
    }
}

pub unsafe fn create_debug_messenger(
    entry: &lye::Entry,
    instance: &lye::Instance,
    debug_stuff: bool,
) -> Option<(
    lye::ext::debug_utils::Instance,
    lye::vk::DebugUtilsMessengerEXT,
)> {
    debug_stuff.then(|| {
        let debug_utils = lye::ext::debug_utils::Instance::load(entry, instance);
        let messenger = debug_utils
            .create_debug_utils_messenger(&create_debug_messenger_create_info(), None)
            .unwrap();
        (debug_utils, messenger)
    })
}

pub type DebugMarker = Option<lye::ext::debug_utils::Device>;

pub unsafe fn create_debug_marker(
    instance: &lye::Instance,
    device: &lye::Device,
) -> lye::ext::debug_utils::Device {
    lye::ext::debug_utils::Device::load(instance, device)
}

pub unsafe extern "system" fn debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagBitsEXT,
    message_types: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: &vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut std::ffi::c_void,
) -> u32 {
    let message_id_number: i32 = callback_data.message_id_number;

    let message_id_name = if callback_data.p_message_id_name.is_null() {
        c""
    } else {
        CStr::from_ptr(callback_data.p_message_id_name)
    };

    let message = if callback_data.p_message.is_null() {
        c""
    } else {
        CStr::from_ptr(callback_data.p_message)
    };

    pub const VERBOSE: u32 = 0b1;
    pub const INFO: u32 = 0b1_0000;
    pub const WARNING: u32 = 0b1_0000_0000;
    pub const ERROR: u32 = 0b1_0000_0000_0000;

    match message_severity.as_raw() {
        VERBOSE => log::debug!(
            "{:?} [{} ({})] : {}\n",
            message_types,
            message_id_name.to_str().unwrap(),
            &message_id_number.to_string(),
            message.to_str().unwrap(),
        ),
        INFO => {
            if message_id_number == 0x4fe1fef9  {
                log::info!("{}", message.to_str().unwrap());
            } else {
                log::info!(
                    "{:?} [{} ({})] : {}\n",
                    message_types,
                    message_id_name.to_str().unwrap(),
                    &message_id_number.to_string(),
                    message.to_str().unwrap(),
                )
            }
        },
        WARNING => log::warn!(
            "{:?} [{} ({})] : {}\n",
            message_types,
            message_id_name.to_str().unwrap(),
            &message_id_number.to_string(),
            message.to_str().unwrap(),
        ),
        ERROR => log::error!(
            "{:?} [{} ({})] : {}\n",
            message_types,
            message_id_name.to_str().unwrap(),
            &message_id_number.to_string(),
            message.to_str().unwrap(),
        ),
        _ => {}
    }

    vk::FALSE
}


