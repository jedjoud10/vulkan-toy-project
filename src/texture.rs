use std::io::Read;

use lye::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};

use crate::context::GraphicsContext;

pub struct Texture {
    pub image: vk::Image,
    pub allocation: Option<Allocation>,
    pub view: vk::ImageView,
    pub mip_views: Option<Vec<vk::ImageView>>,
    pub aspect: vk::ImageAspectFlags,
}

impl Texture {
    pub fn null() -> Self {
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

    pub fn add_mip_views_to_allocator(&self, bindless_allocator: &mut crate::submission_slot::BindlessImageAllocator) -> u32 {
        let old = bindless_allocator.current();
        for image_view in self.mip_views.as_ref().unwrap().iter() {
            bindless_allocator.push(*image_view);
        }
        old
    }
}

/*
pub struct CubeMapTexture {
    pub texture: Texture,
    pub cube_map_view: vk::ImageView,
    pub layer_view: vk::ImageView,
}

impl CubeMapTexture {
    pub fn null() -> Self {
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
*/

/*
impl Drop for Texture {
    fn drop(&mut self) {
        todo!()

        device.destroy_image_view(self.image_view, None);
        device.destroy_image(self.image, None);
        allocator.free(self.allocation).unwrap();
    }
}
*/

#[derive(Clone, Copy)]
pub enum FormatType {
    Rgba,
    Rgb,
}

pub unsafe fn create_texture(
    ctx: &GraphicsContext,
    bytes: Option<&[u8]>,
    size: u32,
    texture_type: FormatType,
    srgb: bool,
) -> Texture {
    log::debug!("creating texture ({size}x{size}) (from bytes: {})", bytes.is_some());
    let crate::context::InnerGraphicsContext {
        device,
        queue_family_index,
        host_image_copy_device,
        allocator,
        debug_marker,
        ..
    } = ctx;

    let mut allocator = allocator.lock().unwrap();

    let queue_family_indices = [*queue_family_index];

    let (format, ctt_compressed_format) = match (texture_type, srgb) {
        (FormatType::Rgba, true) => (vk::Format::BC7_SRGB_BLOCK, ctt::Format::BC7_UNORM_BLOCK),
        (FormatType::Rgba, false) => (vk::Format::BC7_UNORM_BLOCK, ctt::Format::BC7_UNORM_BLOCK),
        (FormatType::Rgb, true) => (vk::Format::BC1_RGB_SRGB_BLOCK, ctt::Format::BC1_RGB_UNORM_BLOCK),
        (FormatType::Rgb, false) => (vk::Format::BC1_RGB_UNORM_BLOCK, ctt::Format::BC1_RGB_UNORM_BLOCK),
    };

    let alpha = match texture_type {
        FormatType::Rgba => true,
        FormatType::Rgb => false,
    };

    let mip_levels = (size.ilog2() - 1).max(1);

    let image_create_info = vk::ImageCreateInfo::default()
        .extent(vk::Extent3D {
            width: size,
            height: size,
            depth: 1,
        })
        .format(format)
        .image_type(vk::ImageType::TYPE_2D)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .mip_levels(mip_levels)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .flags(vk::ImageCreateFlags::empty())
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::HOST_TRANSFER_EXT)
        .samples(vk::SampleCountFlagBits::TYPE_1)
        .queue_family_indices(&queue_family_indices)
        .tiling(vk::ImageTiling::OPTIMAL)
        .array_layers(1);
    let image = device.create_image(&image_create_info, None).unwrap();
    crate::debug::set_object_name(image, debug_marker, "Texture");

    let requirements = device.get_image_memory_requirements(image);
    let allocation = allocator
        .allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
            name: "",
            requirements,
            linear: false,
            allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
            location: gpu_allocator::MemoryLocation::GpuOnly,
        })
        .unwrap();
    device.bind_image_memory(image, allocation.memory(), allocation.offset()).unwrap();

    let image_subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_array_layer(0)
        .layer_count(1)
        .base_mip_level(0)
        .level_count(mip_levels);

    let transition = vk::HostImageLayoutTransitionInfoEXT::default()
        .image(image)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .subresource_range(image_subresource_range);

    host_image_copy_device.transition_image_layout(&[transition]).unwrap();

    if let Some(original_image_bytes) = bytes {
            
        let surface = ctt::Surface {
            data: original_image_bytes.to_vec(),
            width: size,
            height: size,
            depth: 1,
            stride: size * 4,
            slice_stride: 0,
            format: ctt::Format::R8G8B8A8_UNORM,
            color_space: if srgb { ctt::ColorSpace::Srgb } else { ctt::ColorSpace::Linear },
            
            // TODO: wtf is wrong with alpha here?
            alpha: ctt::AlphaMode::Opaque,
        };

        let ctt_image = ctt::Image { surfaces: vec![vec![surface]], kind: ctt::TextureKind::Texture2D };

        let output = ctt::convert(ctt_image, ctt::ConvertSettings {
            format: Some(ctt::TargetFormat::Compressed { format: ctt_compressed_format, encoder: ctt::encoders::Encoder::Auto }),
            container: ctt::Container::Raw,
            mipmap: true,
            mipmap_filter: ctt::MipmapFilter::CatmullRom,
            quality: ctt::Quality::UltraFast,
            ..Default::default()
        }).unwrap();

        let mips = match output {
            ctt::PipelineOutput::Encoded(_) => unreachable!(),
            ctt::PipelineOutput::Raw(ref bytes) => &bytes.surfaces[0],
        };

        log::debug!("uploading {mip_levels} compressed mips using HIC");
        let regions: Vec<vk::MemoryToImageCopyEXT> = mips.iter().take(mip_levels as usize).enumerate().map(|(mip, mip_surface)| {
            let mip = mip as u32;
            let mip_size = size >> mip;
            let mip_bytes = mip_surface.data.as_slice();

            let image_subresource_layers = vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .mip_level(mip)
                .layer_count(1)
                .base_array_layer(0);

            
        
            vk::MemoryToImageCopyEXT::default()
                .host_pointer(mip_bytes.as_ptr() as *const _)
                .image_extent(vk::Extent3D::default().height(mip_size).width(mip_size).depth(1))
                .image_subresource(image_subresource_layers)
        }).collect::<Vec<_>>();

        let copy_memory_to_image_info = vk::CopyMemoryToImageInfoEXT::default()
            .dst_image(image)
            .dst_image_layout(vk::ImageLayout::GENERAL)
            .flags(vk::HostImageCopyFlagsEXT::empty())
            .regions(&regions);
        host_image_copy_device.copy_memory_to_image(&copy_memory_to_image_info).unwrap();
        
    }
    

    let image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(format)
        .image(image)
        .subresource_range(image_subresource_range)
        .view_type(vk::ImageViewType::TYPE_2D);
    let image_view = device
        .create_image_view(&image_view_create_info, None)
        .unwrap();

    let transition = vk::HostImageLayoutTransitionInfoEXT::default()
        .image(image)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
        .subresource_range(image_subresource_range);

    host_image_copy_device.transition_image_layout(&[transition]).unwrap();

    Texture {
        image,
        allocation: Some(allocation),
        view: image_view,
        mip_views: None,
        aspect: vk::ImageAspectFlags::COLOR,
    }
}


pub unsafe fn create_texture2(
    ctx: &GraphicsContext,
    format: vk::Format,
    extent: vk::Extent3D,
    name: &str,
    image_type: vk::ImageType,
    mip_levels: Option<u32>,
    layers: Option<u32>,
    generate_mip_views: bool,
    aspect: vk::ImageAspectFlags,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
) -> Texture {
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


    let queue_family_indices = [queue_family_index];
    let image_create_info = vk::ImageCreateInfo::default()
        .extent(extent)
        .format(format)
        .image_type(image_type)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .mip_levels(mip_levels.unwrap_or(1))
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .usage(usage)
        .samples(vk::SampleCountFlagBits::TYPE_1)
        .queue_family_indices(&queue_family_indices)
        .tiling(vk::ImageTiling::OPTIMAL)
        .array_layers(layers.unwrap_or(1))
        .flags(flags);
    let image = device.create_image(&image_create_info, None).unwrap();
    let requirements = device.get_image_memory_requirements(image);

    let image_allocation = allocator
        .allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
            name: &format!("Image Allocation"),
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

    let image_view_type = if image_type == vk::ImageType::TYPE_2D {
        vk::ImageViewType::TYPE_2D
    } else {
        vk::ImageViewType::TYPE_3D
    };

    let image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(format)
        .image(image)
        .subresource_range(entire_subresource_range)
        .view_type(image_view_type);
    let image_view = device
        .create_image_view(&image_view_create_info, None)
        .unwrap();

    let mip_views = generate_mip_views.then(|| {
        let mip_levels = mip_levels.unwrap();
        let mut mips_views = Vec::<vk::ImageView>::new();
        for mip_level in 0..mip_levels {
            let specific_mip_image_view_create_info = vk::ImageViewCreateInfo::default()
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
                .view_type(image_view_type);
            let image_view = device
                .create_image_view(&specific_mip_image_view_create_info, None)
                .unwrap();
            mips_views.push(image_view);
        }
        mips_views
    });

    Texture {
        image,
        allocation: Some(image_allocation),
        view: image_view,
        mip_views,
        aspect,
    }
}
