use ash::vk;

// for some reason using 2 gives the least amount of microstuttering???
// idfk...
pub const SWAPCHAIN_IMAGES: usize = 6;


pub type SurfaceType = (ash::khr::surface::Instance, vk::SurfaceKHR);


pub struct Swapchain {
    swapchain_format: vk::Format,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_image_views: Vec<vk::ImageView>,
    // render_finished_semaphores: SmallVec<[vk::Semaphore; swapchain::SWAPCHAIN_IMAGES]>,
}


pub unsafe fn create_swapchain(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface_khr: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
    extent: vk::Extent2D,
    binder: &Option<ash::ext::debug_utils::Device>,
    last_swapchain: Option<vk::SwapchainKHR>,
) -> (
    ash::khr::swapchain::Device,
    vk::SwapchainKHR,
    Vec<vk::Image>,
    Vec<vk::ImageView>,
    vk::Format,
) {    
    let present_modes: Vec<vk::PresentModeKHR> = surface_loader
        .get_physical_device_surface_present_modes(physical_device, surface_khr)
        .unwrap();
    log::debug!("present modes {:?}", present_modes);
    

    let surface_formats: Vec<vk::SurfaceFormatKHR> = surface_loader
        .get_physical_device_surface_formats(physical_device, surface_khr)
        .unwrap();

    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE;

    let mut supported_format: Option<vk::SurfaceFormatKHR> = None;
    
    for surface_format in surface_formats.iter() {
        let swapchain_format = surface_format.format;
        log::debug!("checking surface format {swapchain_format:?}");
    
        let image_format_properties = instance.get_physical_device_image_format_properties(physical_device, swapchain_format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty());
        
        if let Ok(properties) = image_format_properties {
            log::debug!("check ok");
            log::debug!("{:?}", properties);

            if properties.max_array_layers > 0 {
                supported_format = Some(*surface_format);
                break;
            }

            // TODO: add more tests to make sure we pick the best surface out of all of em
        } else {
            log::warn!("format not supported!")
        }
    }

    let swapchain_format = supported_format.expect("no supported format bruh");
    
    let test = surface_loader
        .get_physical_device_surface_capabilities(physical_device, surface_khr)
        .unwrap();
    log::debug!("surface min image cnt: {}", test.min_image_count);
    log::debug!("surface max image cnt: {}", test.max_image_count);
    

    let swapchain_create_info = vk::SwapchainCreateInfoKHR::default()
        .surface(surface_khr)
        .min_image_count(SWAPCHAIN_IMAGES as u32)
        .image_format(swapchain_format.format)
        .image_color_space(swapchain_format.color_space)
        .image_extent(extent)
        .image_array_layers(1)
        .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .image_usage(usage)
        .clipped(true)
        .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
        .old_swapchain(last_swapchain.unwrap_or(vk::SwapchainKHR::null()))
        .present_mode(vk::PresentModeKHR::IMMEDIATE);

    let swapchain_loader = ash::khr::swapchain::Device::new(instance, device);
    let swapchain = swapchain_loader
        .create_swapchain(&swapchain_create_info, None)
        .unwrap();
    let images = swapchain_loader.get_swapchain_images(swapchain).unwrap();
    let image_views = images.iter().map(|swapchain_image| {
        let subresource_range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);

        let image_view_create_info = vk::ImageViewCreateInfo::default()
            .components(vk::ComponentMapping::default())
            .flags(vk::ImageViewCreateFlags::empty())
            .format(swapchain_format.format)
            .image(*swapchain_image)
            .subresource_range(subresource_range)
            .view_type(vk::ImageViewType::TYPE_2D);

        device.create_image_view(&image_view_create_info, None).unwrap()
    }).collect::<Vec<vk::ImageView>>();
    
    for (i, image) in images.iter().enumerate() {
        crate::debug::set_object_name(*image, binder, format!("swapchain image {i}"));
    }

    for (i, image_view) in image_views.iter().enumerate() {
        crate::debug::set_object_name(*image_view, binder, format!("swapchain image view {i}"));
    }
    
    (swapchain_loader, swapchain, images, image_views, swapchain_format.format)
}


pub unsafe fn create_swapchain_device_find_format(
    instance: &ash::Instance,
    surface_loader: &ash::khr::surface::Instance,
    surface_khr: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: &ash::Device,
) -> (
    ash::khr::swapchain::Device,
    vk::Format,
) {    
    let present_modes: Vec<vk::PresentModeKHR> = surface_loader
        .get_physical_device_surface_present_modes(physical_device, surface_khr)
        .unwrap();
    log::debug!("present modes {:?}", present_modes);
    

    let surface_formats: Vec<vk::SurfaceFormatKHR> = surface_loader
        .get_physical_device_surface_formats(physical_device, surface_khr)
        .unwrap();

    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE;

    let mut supported_format: Option<vk::SurfaceFormatKHR> = None;
    
    for surface_format in surface_formats.iter() {
        let swapchain_format = surface_format.format;
        log::debug!("checking surface format {swapchain_format:?}");
    
        let image_format_properties = instance.get_physical_device_image_format_properties(physical_device, swapchain_format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, vk::ImageCreateFlags::empty());
        
        if let Ok(properties) = image_format_properties {
            log::debug!("check ok");
            log::debug!("{:?}", properties);

            if properties.max_array_layers > 0 {
                supported_format = Some(*surface_format);
                break;
            }

            // TODO: add more tests to make sure we pick the best surface out of all of em
        } else {
            log::warn!("format not supported!")
        }
    }

    let swapchain_format = supported_format.expect("no supported format bruh");
    
    let test = surface_loader
        .get_physical_device_surface_capabilities(physical_device, surface_khr)
        .unwrap();
    log::debug!("surface min image cnt: {}", test.min_image_count);
    log::debug!("surface max image cnt: {}", test.max_image_count);
    
    let swapchain_loader = ash::khr::swapchain::Device::new(instance, device);
    
    (swapchain_loader, swapchain_format.format)
}