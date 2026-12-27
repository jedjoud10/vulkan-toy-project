use lye::vk;
use gpu_allocator::vulkan::Allocation;

use crate::{context::GraphicsContext, debug::DebugMarker, texture::Texture};


pub struct RenderTargetsData {    
    pub rendered_image: Texture,
    pub rendered_depth: Texture,
    pub bloom_image: Texture,
    pub clouds_image: Texture,
}

impl RenderTargetsData {
    pub unsafe fn create_constant_descriptor_sets(
    ) -> Self {
        Self {
            rendered_image: Texture::null(),
            rendered_depth: Texture::null(),
            bloom_image: Texture::null(),
            clouds_image: Texture::null()     
        }
    }
    
    pub unsafe fn recreate_rt_images_and_image_views_and_update_descriptor_sets(
        &mut self,
        ctx: &GraphicsContext,
        extent: vk::Extent2D,
        scaling_factor: u32,
    ) {
        log::debug!("recreate images & descriptor set stuff for per-frame-data...");

        let rendered_image_format = vk::Format::R16G16B16A16_SFLOAT;
        let rendered_image = crate::texture::create_render_target(
            ctx,
            rendered_image_format,
            extent,
            scaling_factor,
            "Tmp Rendered Texture (pre-process)",
            None,
            false,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED
        );

        let clouds = crate::texture::create_render_target(
            ctx,
            rendered_image_format,
            vk::Extent2D {
                width: extent.width / 4,
                height: extent.height / 4,
            },
            scaling_factor,
            "Clouds Render Target",
            None,
            false,
            vk::ImageAspectFlags::COLOR,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED
        );

        let depth_image_format = vk::Format::D32_SFLOAT;
        let rendered_depth = crate::texture::create_render_target(
            ctx,
            depth_image_format,
            extent,
            scaling_factor,
            "Depth Texture",
            None,
            false,
            vk::ImageAspectFlags::DEPTH,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        );

        let scaled = vek::Vec2::new(extent.width, extent.height) / scaling_factor;
        let bloom_mip_levels = scaled.map(|x| u32::ilog2(x)).reduce_min() - 2;

        let bloom_image = crate::texture::create_render_target(
            ctx,
            rendered_image_format,
            extent,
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