use std::ffi::CStr;

use lye::vk;

use crate::swapchain::SurfaceType;

pub struct PhysicalDeviceAndScore {
    pub score: u32,
    pub intermediates: crate::device::Intermediates,
    pub optional_extensions: crate::device::PhysicalDeviceSupportedOptionalExtensions,
    pub physical_device: vk::PhysicalDevice
}

// Check wether or not a physical device is suitable for rendering
// This checks the minimum requirements that we need to achieve to be able to render
pub(super) unsafe fn get_physical_device_score(
    physical_device: vk::PhysicalDevice,
    instance: &lye::Instance,
    surface_data: &Option<SurfaceType>,
) -> Option<PhysicalDeviceAndScore> {
    let properties = instance.get_physical_device_properties(physical_device);

    log::info!(
        "checking physical device {}...",
        CStr::from_ptr(properties.device_name.as_ptr())
            .to_str()
            .unwrap()
    );

    let (intermediates, ext) = crate::device::get_physical_device_features_and_check(instance, physical_device, surface_data.is_some())?;
    

    let physical_device_limits_supported =
        properties.limits.timestamp_period > 0f32;
    
    let mut score = 0;

    let mut requires_surface_or_default = true;
    if let Some((surface_loader, surface_khr)) = surface_data {
        let surface_capabilities: vk::SurfaceCapabilitiesKHR = surface_loader
            .get_physical_device_surface_capabilities(physical_device, *surface_khr)
            .unwrap();
        let present_modes: Vec<vk::PresentModeKHR> = surface_loader
            .get_physical_device_surface_present_modes(physical_device, *surface_khr)
            .unwrap();
        let surface_formats: Vec<vk::SurfaceFormatKHR> = surface_loader
            .get_physical_device_surface_formats(physical_device, *surface_khr)
            .unwrap();
        let min = surface_capabilities.min_image_count;
        let max = surface_capabilities.max_image_count;
        let double_buffering_supported = surface_capabilities.min_image_count >= 2;
        log::info!("double buffering: {double_buffering_supported}. min image count: {min}, max image count: {max}");

        let present_modes_supported = present_modes
            .iter()
            .find(|&&present| {
                matches!(present, vk::PresentModeKHR::FIFO_RELAXED)
                    || matches!(present, vk::PresentModeKHR::IMMEDIATE)
            })
            .is_some();

        log::info!("present modes supported: {present_modes_supported}");
        let surface_compatible = surface_formats
            .iter()
            .find(|format| {
                let format_ = format.format == vk::Format::B8G8R8A8_SRGB;
                let color_space_ = format.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR;
                format_ && color_space_
            })
            .is_some();
        log::info!("compatible surface: {surface_compatible}");

        if !double_buffering_supported || !present_modes_supported || !surface_compatible {
            requires_surface_or_default = false;
        }
    }

    if !requires_surface_or_default || !physical_device_limits_supported {
        return None;
    }
    
    if properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
        score += 100;
    }

    log::info!("physical device score: {:?}", score);

    Some(PhysicalDeviceAndScore { score, intermediates, physical_device, optional_extensions: ext })
}
