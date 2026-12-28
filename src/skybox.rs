use lye::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};

use crate::context::GraphicsContext;


pub struct Skybox {
    pub skybox_image: crate::texture::Texture,
    pub ambient_skybox_image: crate::texture::Texture,
    pub clouds_image: crate::texture::Texture,
    pub baked_clouds_image: crate::texture::Texture,
    pub shadow_cloud_map_image: crate::texture::Texture,
    


    pub skybox_image_view: vk::ImageView,
    pub skybox_array_image_view: vk::ImageView,
    pub ambient_skybox_image_view: vk::ImageView,
    pub ambient_skybox_array_image_view: vk::ImageView,
    pub clouds_image_view: vk::ImageView,
}

impl Skybox {
    pub unsafe fn destroy(mut self, device: &lye::Device, allocator: &mut Allocator) {
        self.skybox_image.destroy(device, allocator);
        self.clouds_image.destroy(device, allocator);
        self.ambient_skybox_image.destroy(device, allocator);
        self.baked_clouds_image.destroy(device, allocator);
        self.shadow_cloud_map_image.destroy(device, allocator);

        device.destroy_image_view(self.skybox_image_view, None);
        device.destroy_image_view(self.skybox_array_image_view, None);

        device.destroy_image_view(self.ambient_skybox_image_view, None);
        device.destroy_image_view(self.ambient_skybox_array_image_view, None);
                
        device.destroy_image_view(self.clouds_image_view, None);
    }
}

pub const AMBIENT_SKYBOX_RESOLUTION: u32 = 16;
pub const SKYBOX_RESOLUTION: u32 = 256;
pub const CLOUDS_RESOLUTION: u32 = 512;
pub const BAKED_CLOUDS_RESOLUTION: u32 = 64;
pub const SHADOW_CLOUD_MAP_RESOLUTION: u32 = 256;

const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;



pub unsafe fn create_skybox(
    ctx: &GraphicsContext,
) -> Skybox {
    let flat_clouds = crate::texture::create_texture2(
        ctx,
        FORMAT,
        vk::Extent3D {
            width: CLOUDS_RESOLUTION,
            height: CLOUDS_RESOLUTION,
            depth: 1,
        },
        "clouds",
        vk::ImageType::TYPE_2D,
        None,
        None,
        false,
        vk::ImageAspectFlags::COLOR,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
        vk::ImageCreateFlags::empty(),
    );

    let baked_clouds_image = crate::texture::create_texture2(
        ctx,
        vk::Format::R8G8B8A8_SNORM,
        vk::Extent3D {
            width: BAKED_CLOUDS_RESOLUTION,
            height: BAKED_CLOUDS_RESOLUTION,
            depth: BAKED_CLOUDS_RESOLUTION,
        },
        "baked-clouds",
        vk::ImageType::TYPE_3D,
        None,
        None,
        false,
        vk::ImageAspectFlags::COLOR,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
        vk::ImageCreateFlags::empty(),
    );

    let shadow_cloud_map_image = crate::texture::create_texture2(
        ctx,
        vk::Format::R8_UNORM,
        vk::Extent3D {
            width: SHADOW_CLOUD_MAP_RESOLUTION,
            height: SHADOW_CLOUD_MAP_RESOLUTION,
            depth: 1,
        },
        "shadow-cloud-map",
        vk::ImageType::TYPE_2D,
        None,
        None,
        false,
        vk::ImageAspectFlags::COLOR,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
        vk::ImageCreateFlags::empty(),
    );

    let ambient_skybox_image = crate::texture::create_texture2(
        ctx,
        FORMAT,
        vk::Extent3D {
            width: AMBIENT_SKYBOX_RESOLUTION,
            height: AMBIENT_SKYBOX_RESOLUTION,
            depth: 1,
        },
        "ambient skybox",
        vk::ImageType::TYPE_2D,
        None,
        Some(6),
        false,
        vk::ImageAspectFlags::COLOR,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
        vk::ImageCreateFlags::CUBE_COMPATIBLE,
    );

    let skybox_image = crate::texture::create_texture2(
        ctx,
        FORMAT,
        vk::Extent3D {
            width: SKYBOX_RESOLUTION,
            height: SKYBOX_RESOLUTION,
            depth: 1,
        },
        "skybox",
        vk::ImageType::TYPE_2D,
        None,
        Some(6),
        false,
        vk::ImageAspectFlags::COLOR,
        vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::HOST_TRANSFER_EXT,
        vk::ImageCreateFlags::CUBE_COMPATIBLE,
    );
    
    let skybox_image_subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_array_layer(0)
        .layer_count(6)
        .base_mip_level(0)
        .level_count(1);
    let clouds_image_subresource_range = vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_array_layer(0)
        .layer_count(1)
        .base_mip_level(0)
        .level_count(1);

    /*
    let skybox_image_layout_transition = vk::HostImageLayoutTransitionInfoEXT::default()
        .image(skybox_image)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .subresource_range(skybox_image_subresource_range);
    let ambient_skybox_image_layout_transition = vk::HostImageLayoutTransitionInfoEXT::default()
        .image(ambient_skybox_image)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .subresource_range(skybox_image_subresource_range);
    let clouds_image_layout_transition = vk::HostImageLayoutTransitionInfoEXT::default()
        .image(clouds_image)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .subresource_range(clouds_image_subresource_range);

    host_image_copy_device.transition_image_layout(&[skybox_image_layout_transition, ambient_skybox_image_layout_transition, clouds_image_layout_transition]).unwrap();
    */

    let skybox_image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(FORMAT)
        .image(skybox_image.image)
        .subresource_range(skybox_image_subresource_range)
        .view_type(vk::ImageViewType::CUBE);
    let skybox_image_view = ctx.device
        .create_image_view(&skybox_image_view_create_info, None)
        .unwrap();

    
    let ambient_skybox_image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(FORMAT)
        .image(ambient_skybox_image.image)
        .subresource_range(skybox_image_subresource_range)
        .view_type(vk::ImageViewType::CUBE);
    let ambient_skybox_image_view = ctx.device
        .create_image_view(&ambient_skybox_image_view_create_info, None)
        .unwrap();

    let skybox_image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(FORMAT)
        .image(skybox_image.image)
        .subresource_range(skybox_image_subresource_range)
        .view_type(vk::ImageViewType::TYPE_2D_ARRAY);
    let skybox_array_image_view = ctx.device
        .create_image_view(&skybox_image_view_create_info, None)
        .unwrap();

    let ambient_skybox_image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(FORMAT)
        .image(ambient_skybox_image.image)
        .subresource_range(skybox_image_subresource_range)
        .view_type(vk::ImageViewType::TYPE_2D_ARRAY);
    let ambient_skybox_array_image_view = ctx.device
        .create_image_view(&ambient_skybox_image_view_create_info, None)
        .unwrap();


    let clouds_image_view_create_info = vk::ImageViewCreateInfo::default()
        .components(vk::ComponentMapping::default())
        .flags(vk::ImageViewCreateFlags::empty())
        .format(FORMAT)
        .image(flat_clouds.image)
        .subresource_range(clouds_image_subresource_range)
        .view_type(vk::ImageViewType::TYPE_2D);
    let clouds_image_view = ctx.device
        .create_image_view(&clouds_image_view_create_info, None)
        .unwrap();

    Skybox {
        shadow_cloud_map_image,
        skybox_image_view,
        skybox_array_image_view,
        clouds_image_view,
        ambient_skybox_image_view,
        ambient_skybox_array_image_view,
    
        baked_clouds_image,
        skybox_image,
        ambient_skybox_image,
        clouds_image: flat_clouds,
    }
}