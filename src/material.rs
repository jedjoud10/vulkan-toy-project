use std::{borrow::Cow, io::{BufRead, Read}};

use ash::vk;
use bytemuck::{Pod, Zeroable, bytes_of, cast_slice};
use gpu_allocator::vulkan::{Allocation, Allocator};
use image::{EncodableLayout, GenericImage, GenericImageView};

use bitflags::bitflags;
use crate::{buffer, others, per_frame_data, renderer::GraphicsContext, texture::{self, Texture, create_texture}};

bitflags! {
    #[derive(Clone, Copy, Pod, Zeroable)]
    #[repr(C)]
    pub struct GpuMaterialFlags: u8 {
        const HAS_HEIGHT_MAP = 1;
    }
}


#[derive(Clone, Copy, Pod, Zeroable)]
#[repr(C)]
pub struct GpuMaterialInfo(u32);

impl GpuMaterialInfo {
    // 8 bits for the flags, and 24 bits for index
    pub fn from_material(mat: &Material) -> Self {
        assert!(mat.flags.bits() < 255);
        assert!(mat.base_index < (1<<24));
        
        Self((mat.flags.bits() as u32) << 24 | mat.base_index)
    }
}

// packed format:
// tex1: diffuse(rgb) + ao
// tex2: normal(xy) + roughness + metallic 
pub struct Material {
    pub tex1: Texture,
    pub tex2: Texture,
    pub flags: GpuMaterialFlags,
    pub base_index: u32,
}

const CONST_TEXTURE_RESOLUTION: u32 = 1024; 
const RESIZE_IMAGE_FILTER: image::imageops::FilterType = image::imageops::FilterType::CatmullRom;


fn load_dynamic_image(image_file_bytes: &[u8], size: u32) -> image::DynamicImage {
    let dynamic_image = image::load_from_memory(image_file_bytes).unwrap();

    let dynamic_image = if size != dynamic_image.width() {
        dynamic_image.resize_exact(size, size, RESIZE_IMAGE_FILTER)
    } else {
        dynamic_image
    };
    dynamic_image
}


fn store_in_channel_old(
    arm_texture: &mut image::FlatSamples<Vec<u8>>, 
    single_channel_image: image::DynamicImage,
    channel: u32,
    size: u32
) {
    let single_channel_image = if size != single_channel_image.width() {
        single_channel_image.resize_exact(size, size, RESIZE_IMAGE_FILTER)
    } else {
        single_channel_image
    };

    for x in 0..size {
        for y in 0..size {
            *arm_texture.get_mut_sample(channel as u8, x, y).unwrap() = single_channel_image.get_pixel(x, y).0[0];
        }
    }
}

/*
// assumes that dst_iamge and src_image have the same size
fn store_in_channel(
    dst_image: &mut image::FlatSamples<&mut [u8]>,
    src_image: &image::DynamicImage,
    dst_channel: u32,
    src_channel: u32,
    size: u32
) {
    for x in 0..size {
        for y in 0..size {
            let dst_byte = dst_image.get_mut_sample(dst_channel as u8, x, y).unwrap(); 
            let src_byte = src_image.get_pixel(x, y).0[src_channel as usize];

            *dst_byte = src_byte;
        }
    }
}
*/


// {name}_arm_1k.jpg
// {name}_diff_1k.jpg
// {name}_nor_gl_1k.png
fn load_channel_map_from_zipped_archive<R: std::io::Seek + std::io::Read>(material_name: &str, map_names: &[&str], stream: &mut zip::ZipArchive<R>) -> Option<Vec<u8>> {
    // either called `diff` or `col` it seems?
    for map_name in map_names {
        // could either be jpg or png, favour png first, then fallback to jpg
        for file_extension in ["png", "jpg"] {
            
            // TODO: wow this is horrible. fix this bs
            let s = format!("/textures/{material_name}_{map_name}_1k.{file_extension}");

            let p = std::path::Path::new(&s);
            log::debug!("checking zipped path: {:?}", &p);
            if let Ok(mut albedo_file) = stream.by_path(p) {
                log::debug!("file exists, loading zipped data");
                let mut data = vec![0; albedo_file.size() as usize];
                albedo_file.read_exact(&mut data).unwrap();
                return Some(data);
            }
        }
    };

    None
}

impl Material {
    pub unsafe fn new_packed_zip(
        ctx: &GraphicsContext,
        name: &str,
    ) -> Self {
        let zipped = others::load_material_texture(&format!("{name}_1k.zip")).unwrap();

        let reader = std::io::Cursor::new(zipped);
        let mut stream = zip::read::ZipArchive::new(reader).unwrap();

        let albedo_data = load_channel_map_from_zipped_archive(name, &["diff", "col"], &mut stream).expect("could not read albedo map");
        let normal_data = load_channel_map_from_zipped_archive(name, &["nor_gl"], &mut stream).expect("could not read normal map");
        let arm_data = load_channel_map_from_zipped_archive(name, &["arm"], &mut stream).expect("could not read arm map");
        let height_data = load_channel_map_from_zipped_archive(name, &["height"], &mut stream);        
        
        let size = CONST_TEXTURE_RESOLUTION;
        
        let mut albedo_texture_data: Option<image::DynamicImage> = None;
        let mut normal_texture_data: Option<image::DynamicImage> = None;
        let mut arm_texture_data: Option<image::DynamicImage> = None;
        let mut height_texture_data: Option<image::DynamicImage> = None;
        
        rayon::scope(|scope| {
            scope.spawn(|_| albedo_texture_data = Some(load_dynamic_image(&albedo_data, size)));
            scope.spawn(|_| normal_texture_data = Some(load_dynamic_image(&normal_data, size)));
            scope.spawn(|_| arm_texture_data = Some(load_dynamic_image(&arm_data, size)));
            scope.spawn(|_| height_texture_data = height_data.map(|height_data| load_dynamic_image(&height_data, size)));
        });

        let mut flags = GpuMaterialFlags::empty();
        if height_texture_data.is_some() {
            flags |= GpuMaterialFlags::HAS_HEIGHT_MAP;
        }

        let tex1 = create_tex1_from_maps(ctx, size, albedo_texture_data.expect("missing albedo map"), height_texture_data, arm_texture_data.as_ref().expect("missing ARM map"));
        let tex2 = create_tex2_from_maps(ctx, size, normal_texture_data.expect("missing normal map"), arm_texture_data.expect("missing ARM map"));
        


        Self {
            tex1,
            tex2,
            flags: GpuMaterialFlags::empty(),
            base_index: 0,
        }
    }

    pub unsafe fn new(
        ctx: &GraphicsContext,
        name: &str,
    ) -> Self {
        let load_file = |thing_in_middle: &str| -> Option<Cow<'static, [u8]>> {
            others::load_material_texture(&format!("{name}_{thing_in_middle}_1k.png")).or_else(|| others::load_material_texture(&format!("{name}_{thing_in_middle}_1k.jpg")))
        };

        let size = CONST_TEXTURE_RESOLUTION;
        let albedo_texture_bytes = &load_file("color").unwrap();
        let normal_texture_bytes = &load_file("normal_opengl").unwrap();
        let height_texture_bytes = &load_file("height");
        
        let mut flags = GpuMaterialFlags::empty();
        if height_texture_bytes.is_some() {
            flags |= GpuMaterialFlags::HAS_HEIGHT_MAP;
        }

        let mut arm_texture = image::RgbImage::new(size, size).into_flat_samples();
        
        // default ARM values:
        // AO: 1
        // ROUGHNESS: 1
        // METALLIC: 0
        let (pixels, _) = arm_texture.samples.as_chunks_mut::<3>();
        pixels.fill([u8::MAX, u8::MAX, 0]);

        if let Some(ao_image_file_bytes) = load_file("ao") {
            let dynamic_image = image::load_from_memory(&ao_image_file_bytes).unwrap();
            store_in_channel_old(&mut arm_texture, dynamic_image, 0, size);
        }

        if let Some(ao_image_file_bytes) = load_file("roughness") {
            let dynamic_image = image::load_from_memory(&ao_image_file_bytes).unwrap();
            store_in_channel_old(&mut arm_texture, dynamic_image, 1, size);
        }

        if let Some(ao_image_file_bytes) = load_file("metallic") {
            let dynamic_image = image::load_from_memory(&ao_image_file_bytes).unwrap();
            store_in_channel_old(&mut arm_texture, dynamic_image, 2, size);
        }
        
        let arm_dynamic_image = image::DynamicImage::ImageRgb8(image::RgbImage::from_vec(size, size, arm_texture.samples).unwrap());
        
        let tex1 = create_tex1_from_maps(ctx, size, image::load_from_memory(albedo_texture_bytes).expect("missing albedo map"), None, &arm_dynamic_image);
        let tex2 = create_tex2_from_maps(ctx, size, image::load_from_memory(normal_texture_bytes).expect("missing normal map"), arm_dynamic_image);
        
        Self {
            tex1,
            tex2,
            flags: GpuMaterialFlags::empty(),
            base_index: 0,
        }
    }

    pub unsafe fn destroy(self, device: &ash::Device, allocator: &mut Allocator) {
        self.tex1.destroy(device, allocator);
        self.tex2.destroy(device, allocator);
    }
    
    pub fn add_per_frame_sampled_images(&mut self, sampled_image_infos: &mut per_frame_data::PerFrameAllocator) {
        self.base_index = sampled_image_infos.current() as u32;

        sampled_image_infos.push(self.tex1.image_view);
        sampled_image_infos.push(self.tex2.image_view);
    }
}

unsafe fn create_tex1_from_maps(
    ctx: &GraphicsContext<'_>,
    size: u32,
    albedo_texture_data: image::DynamicImage,
    height_texture_data: Option<image::DynamicImage>,
    arm_texture_data: &image::DynamicImage
) -> Texture {
    let mut dynamic_image = image::DynamicImage::new_rgba8(size, size);

    // if let Some(height_texture_data) = height_texture_data {
    //     log::debug!("heightmap available, writing to alpha of TEX1");
    //     store_in_channel(dst, &height_texture_data, 3, 0, size);
    // }

    for x in 0..size {
        for y in 0..size {
            let albedo_map_pixel = albedo_texture_data.get_pixel(x, y).0;
            let arm_map_pixel = arm_texture_data.get_pixel(x, y).0;
            
            let mut pixel = albedo_map_pixel;
            
            // AO value is stored in the ALPHA of the albedo map!
            pixel[3] = arm_map_pixel[0];

            dynamic_image.put_pixel(x, y, image::Rgba(pixel));
        }
    }
    

    let tex1_bytes = dynamic_image.to_rgba8();
    let tex1 = create_texture(ctx, Some(&tex1_bytes), size, texture::FormatType::Rgba, true);
    tex1
}

unsafe fn create_tex2_from_maps(
    ctx: &GraphicsContext<'_>,
    size: u32,
    normal_texture_data: image::DynamicImage,
    arm_texture_data: image::DynamicImage
) -> Texture {
    let mut dynamic_image = image::DynamicImage::new_rgba8(size, size);

    // let dst: &mut image::ImageBuffer<image::Rgba<u8>, Vec<u8>> = dynamic_image.as_mut_rgba8().unwrap();
    // copy albedo map to rgb of tex1
    // let mut dst = dst.as_flat_samples_mut();
    // dst.as_mut_slice().copy_from_slice(albedo_dynamic_image.as_flat_samples().as_slice());
    // dynamic_image.copy_from(&normal_texture_data, 0, 0).unwrap();
    for x in 0..size {
        for y in 0..size {
            let normal_map_pixel = normal_texture_data.get_pixel(x, y).0;
            let arm_map_pixel = arm_texture_data.get_pixel(x, y).0;
            
            dynamic_image.put_pixel(x, y, image::Rgba([normal_map_pixel[0], normal_map_pixel[1], arm_map_pixel[1], arm_map_pixel[2]]));
        }
    }

    let tex2_bytes = dynamic_image.to_rgba8();
    let tex2 = create_texture(ctx, Some(&tex2_bytes), size, texture::FormatType::Rgba, false);
    tex2
}