use lye::vk;
use gpu_allocator::vulkan::Allocation;

use crate::{debug::DebugMarker, context::GraphicsContext};

pub struct RenderTexture {
    pub image: vk::Image,
    pub allocation: Option<Allocation>,
    pub view: vk::ImageView,
    pub mip_views: Option<Vec<vk::ImageView>>,
    pub aspect: vk::ImageAspectFlags,
}

impl RenderTexture {
    fn null() -> Self {
        Self {
            image: vk::Image::null(),
            allocation: None,
            view: vk::ImageView::null(),
            mip_views: None,
            aspect: vk::ImageAspectFlags::default(),
        }
    }

    pub unsafe fn destroy(&mut self, device: &lye::Device, allocator: &mut gpu_allocator::vulkan::Allocator) {
        device.destroy_image_view(self.view, None);

        if let Some(mip_views) = self.mip_views.take() {
            for mip_view in mip_views {
                device.destroy_image_view(mip_view, None);
                log::info!("destroyed bloom image view");
            }
        }

        device.destroy_image(self.image, None);
        allocator.free(self.allocation.take().unwrap()).unwrap();
    }

    pub fn to_physical_image(&self) -> crate::task_graph::PhysicalImage {
        crate::task_graph::PhysicalImage {
            image: self.image,
            image_view: self.view,
            subresource_range: vk::ImageSubresourceRange::default()
                .aspect_mask(self.aspect)
                .base_array_layer(0)
                .base_mip_level(0)
                .layer_count(vk::REMAINING_ARRAY_LAYERS)
                .level_count(vk::REMAINING_MIP_LEVELS),
        }
    }

    pub fn add_mip_views_to_allocator(&self, bindless_allocator: &mut crate::per_frame_data::BindlessImageAllocator) -> u32 {
        let old = bindless_allocator.current();
        for image_view in self.mip_views.as_ref().unwrap().iter() {
            bindless_allocator.push(*image_view);
        }
        old
    }
}

pub struct RenderTargetsData {    
    pub rendered_image: RenderTexture,
    pub rendered_depth: RenderTexture,
    pub bloom_image: RenderTexture,
    pub clouds_image: RenderTexture,
}

impl RenderTargetsData {
    pub unsafe fn create_constant_descriptor_sets(
    ) -> Self {
        Self {
            clouds_image: RenderTexture::null(),
            rendered_image: RenderTexture::null(),
            rendered_depth: RenderTexture::null(),
            bloom_image: RenderTexture::null()            
        }
    }
    
    pub unsafe fn recreate_rt_images_and_image_views_and_update_descriptor_sets(
        &mut self,
        ctx: &GraphicsContext,
        extent: vk::Extent2D,
        scaling_factor: u32,
    ) {
        let crate::context::InnerGraphicsContext {
            device,
            queue_family_index,
            allocator,
            debug_marker,
            ..
        } = ctx;
        let mut allocator_guard = allocator.lock().unwrap();
        let allocator = &mut *allocator_guard;

        let queue_family_index = *queue_family_index;

        log::debug!("recreate images & descriptor set stuff for per-frame-data...");

        let rendered_image_format = vk::Format::R16G16B16A16_SFLOAT;
        let rendered_image = create_image(
            device,
            rendered_image_format,
            allocator,
            queue_family_index,
            extent,
            debug_marker,
            scaling_factor,
            "Tmp Rendered Texture (pre-process)",
            None,
            false,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
        );

        let clouds = create_image(
            device,
            rendered_image_format,
            allocator,
            queue_family_index,
            vk::Extent2D {
                width: extent.width / 4,
                height: extent.height / 4,
            },
            debug_marker,
            scaling_factor,
            "Clouds Render Target",
            None,
            false,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED
        );

        let depth_image_format = vk::Format::D32_SFLOAT;
        let rendered_depth = create_image(
            device,
            depth_image_format,
            allocator,
            queue_family_index,
            extent,
            debug_marker,
            scaling_factor,
            "Depth Texture",
            None,
            false,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        );

        let scaled = vek::Vec2::new(extent.width, extent.height) / scaling_factor;
        let bloom_mip_levels = scaled.map(|x| u32::ilog2(x)).reduce_min() - 2;

        let bloom_image = create_image(
            device,
            rendered_image_format,
            allocator,
            queue_family_index,
            extent,
            debug_marker,
            scaling_factor,
            "Bloom Texture",
            Some(bloom_mip_levels),
            true,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED
        );
        

        self.rendered_image = rendered_image;
        self.bloom_image = bloom_image;
        self.rendered_depth = rendered_depth;
        self.clouds_image = clouds;
    }
    
    pub unsafe fn destroy_rt_images_and_image_views(&mut self, device: &lye::Device, allocator: &mut gpu_allocator::vulkan::Allocator) {
        self.bloom_image.destroy(device, allocator);
        self.rendered_depth.destroy(device, allocator);
        self.rendered_image.destroy(device, allocator);
        self.clouds_image.destroy(device, allocator);
    }
}


unsafe fn create_image(
    device: &lye::Device,
    format: vk::Format,
    allocator: &mut gpu_allocator::vulkan::Allocator,
    queue_family_index: u32,
    extent: vk::Extent2D,
    debug_marker: &DebugMarker,
    scaling_factor: u32,
    name: &str,
    mip_levels: Option<u32>,
    generate_mip_views: bool,
    aspect: vk::ImageAspectFlags,
    usage: vk::ImageUsageFlags,
) -> RenderTexture {
    let queue_family_indices = [queue_family_index];
    let image_create_info = vk::ImageCreateInfo::default()
        .extent(vk::Extent3D {
            width: extent.width / scaling_factor,
            height: extent.height / scaling_factor,
            depth: 1,
        })
        .format(format)
        .image_type(vk::ImageType::TYPE_2D)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .mip_levels(mip_levels.unwrap_or(1))
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .usage(usage)
        .samples(vk::SampleCountFlagBits::TYPE_1)
        .queue_family_indices(&queue_family_indices)
        .tiling(vk::ImageTiling::OPTIMAL)
        .array_layers(1);
    let image = device.create_image(&image_create_info, None).unwrap();
    let requirements = device.get_image_memory_requirements(image);

    let image_allocation = allocator
        .allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
            name: &format!("{name} Image Allocation"),
            requirements,
            linear: false,
            allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
            location: gpu_allocator::MemoryLocation::GpuOnly,
        })
        .unwrap();

    device
        .bind_image_memory(image, image_allocation.memory(), image_allocation.offset())
        .unwrap();

    crate::debug::set_object_name(image, debug_marker, name);

    let entire_subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(vk::REMAINING_MIP_LEVELS)
        .layer_count(1);

    
    let single_level_subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(aspect)
        .level_count(1)
        .layer_count(1);

    let image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(format)
        .image(image)
        .subresource_range(entire_subresource_range)
        .view_type(vk::ImageViewType::TYPE_2D);
    let image_view = device
        .create_image_view(&image_view_create_info, None)
        .unwrap();

    let mip_views = generate_mip_views.then(|| {
        let mip_levels = mip_levels.unwrap();
        let mut mips_views = Vec::<vk::ImageView>::new();
        for mip_level in 0..mip_levels {
            let bloom_image_view_create_info = vk::ImageViewCreateInfo::default()
                .components(vk::ComponentMapping::default())
                .flags(vk::ImageViewCreateFlags::empty())
                .format(format)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect)
                    .base_array_layer(0)
                    .layer_count(1)
                    .base_mip_level(mip_level)
                    .level_count(1)
                )
                .view_type(vk::ImageViewType::TYPE_2D);
            let image_view = device
                .create_image_view(&bloom_image_view_create_info, None)
                .unwrap();
            mips_views.push(image_view);
        }
        mips_views
    });

    RenderTexture {
        image,
        allocation: Some(image_allocation),
        view: image_view,
        mip_views,
        aspect,
    }
}