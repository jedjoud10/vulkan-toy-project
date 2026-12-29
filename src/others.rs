use std::collections::HashMap;

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use lye::{TaggedStructure, vk};
use smallvec::SmallVec;

use crate::{debug::DebugMarker, context::GraphicsContext, swapchain::SurfaceType};

// apparently on AMD this actually allocates backing memory? or something of the sorts
// might need to modernize and use descriptor buffer and descriptor heaps instead...
pub const STORAGE_IMAGE_COUNT: u32 = 26000;
pub const STORAGE_BUFFER_COUNT: u32 = 160;
pub const UNIFORM_BUFFER_COUNT: u32 = 60;
pub const SAMPLED_IMAGE_COUNT: u32 = 26000;
pub const SAMPLER_COUNT: u32 = 5;
pub const ACCELERATION_STRUCTURES_COUNT: u32 = 1;
pub const MAX_DESCRIPTOR_SETS: u32 = 32;


pub unsafe fn create_descriptor_pool_and_bindless_descriptor_set(device: &lye::Device, debug_marker: &DebugMarker) -> (vk::DescriptorPool, vk::DescriptorSetLayout) {
    let images = vk::DescriptorPoolSize::default()
        .descriptor_count(STORAGE_IMAGE_COUNT*MAX_DESCRIPTOR_SETS)
        .ty(vk::DescriptorType::STORAGE_IMAGE);
    let storage_buffers = vk::DescriptorPoolSize::default()
        .descriptor_count(STORAGE_BUFFER_COUNT*MAX_DESCRIPTOR_SETS)
        .ty(vk::DescriptorType::STORAGE_BUFFER);
    let dynamic_buffers = vk::DescriptorPoolSize::default()
        .descriptor_count(UNIFORM_BUFFER_COUNT*MAX_DESCRIPTOR_SETS)
        .ty(vk::DescriptorType::UNIFORM_BUFFER);
    let sampled_images = vk::DescriptorPoolSize::default()
        .descriptor_count(SAMPLED_IMAGE_COUNT*MAX_DESCRIPTOR_SETS)
        .ty(vk::DescriptorType::SAMPLED_IMAGE);
    let samplers = vk::DescriptorPoolSize::default()
        .descriptor_count(SAMPLER_COUNT*MAX_DESCRIPTOR_SETS)
        .ty(vk::DescriptorType::SAMPLER);
    let acceleration_structures = vk::DescriptorPoolSize::default()
        .descriptor_count(ACCELERATION_STRUCTURES_COUNT*MAX_DESCRIPTOR_SETS)
        .ty(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
    let descriptor_pool_sizes = [images, storage_buffers, dynamic_buffers, sampled_images, samplers, acceleration_structures];

    let descriptor_pool_create_info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(MAX_DESCRIPTOR_SETS)
        .pool_sizes(&descriptor_pool_sizes);
    let descriptor_pool = device
        .create_descriptor_pool(&descriptor_pool_create_info, None)
        .unwrap();
    crate::debug::set_object_name(descriptor_pool, debug_marker, "descriptor pool");
    log::info!("created descriptor pool");


    let bindings = [
        vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_count(STORAGE_IMAGE_COUNT)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .stage_flags(vk::ShaderStageFlags::ALL),
        vk::DescriptorSetLayoutBinding::default()
            .binding(1)
            .descriptor_count(STORAGE_BUFFER_COUNT)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .stage_flags(vk::ShaderStageFlags::ALL),
        vk::DescriptorSetLayoutBinding::default()
            .binding(2)
            .descriptor_count(SAMPLED_IMAGE_COUNT)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .stage_flags(vk::ShaderStageFlags::ALL),
        vk::DescriptorSetLayoutBinding::default()
            .binding(3)
            .descriptor_count(SAMPLER_COUNT)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .stage_flags(vk::ShaderStageFlags::ALL),
        vk::DescriptorSetLayoutBinding::default()
            .binding(4)
            .descriptor_count(ACCELERATION_STRUCTURES_COUNT)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .stage_flags(vk::ShaderStageFlags::ALL),
    ];

    let binding_flags = std::iter::repeat_n(vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND, bindings.len()).collect::<SmallVec<[_; 10]>>();
    let mut descriptor_set_layout_binding_flags_create_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
        .binding_flags(binding_flags.as_slice());

    let descriptor_set_layout_create_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .bindings(&bindings)
        .push(&mut descriptor_set_layout_binding_flags_create_info);
    let descriptor_set_layout = device
        .create_descriptor_set_layout(&descriptor_set_layout_create_info, None)
        .unwrap();
    crate::debug::set_object_name(descriptor_set_layout, debug_marker, "main descriptor set layout");
    log::info!("created bindless descriptor set layout");

    (descriptor_pool, descriptor_set_layout)
}

pub unsafe fn find_appropriate_queue_family_index(
    physical_device: vk::PhysicalDevice,
    queue_family_properties: Vec<vk::QueueFamilyProperties>,
    surface_data: &Option<SurfaceType>,
) -> usize {
    queue_family_properties
        .iter()
        .enumerate()
        .position(|(i, props)| {
            let present = surface_data.as_ref().map(|(surface_loader, surface_khr)| {
                surface_loader
                    .get_physical_device_surface_support(physical_device, i as u32, *surface_khr)
                    .unwrap()
            }).unwrap_or(true);

            let graphics = props.queue_flags.contains(vk::QueueFlags::GRAPHICS);
            let compute = props.queue_flags.contains(vk::QueueFlags::COMPUTE);
            let has_timestamps = props.timestamp_valid_bits > 0;
            present && graphics && compute && has_timestamps
        })
        .unwrap()
}

// https://github.com/pannapudi/myndgera/blob/main/src/vulkan/mod.rs
pub struct TimelineSemaphore {
    inner: vk::Semaphore,
    value: u64,
}

impl TimelineSemaphore {
    pub unsafe fn new(device: &lye::Device, initial_value: Option<u64>) -> Self {
        let mut create_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        
        let create_info_super = vk::SemaphoreCreateInfo::default()
            .push(&mut create_info);

        let inner = device
            .create_semaphore(&create_info_super, None)
            .unwrap();

        Self {
            inner,
            value: initial_value.unwrap_or_default(),
        }
    }

    pub fn advance(&mut self, to: u64) -> (u64, u64) {
        let wait_value = self.value;
        self.value += to;
        let signal_value = wait_value + to;
        (wait_value, signal_value)
    }

    pub fn next_value(&mut self) -> u64 {
        self.advance(1).1
    }

    pub fn value(&self) -> u64 {
        self.value
    }
    
    pub unsafe fn destroy(&self, device: &lye::Device) {
        device.destroy_semaphore(self.inner, None);
    }
}

impl std::ops::Deref for TimelineSemaphore {
    type Target = vk::Semaphore;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

pub unsafe fn create_surface(
    instance: &lye::Instance,
    entry: &lye::Entry,
    window: &winit::window::Window,
) -> (lye::khr::surface::Instance, vk::SurfaceKHR) {
    let factory = lye_window::SurfaceFactory::new(entry, instance, window.display_handle().unwrap().as_raw()).unwrap();
    let surface_khr = factory.create_surface(window.window_handle().unwrap().as_raw(), None).unwrap();
    let surface_loader = lye::khr::surface::Instance::load(entry, instance);
    
    (surface_loader, surface_khr)
}

pub unsafe fn begin_recording(ctx: &GraphicsContext) -> vk::CommandBuffer {
    let cmd_buffer_create_info = vk::CommandBufferAllocateInfo::default()
        .command_buffer_count(1)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_pool(ctx.pool);
    let cmd = ctx.device
        .allocate_command_buffers(&cmd_buffer_create_info)
        .unwrap()[0];
    ctx.device.begin_command_buffer(cmd, &Default::default()).unwrap();

    cmd
}

pub unsafe fn end_recording_and_submit(ctx: &GraphicsContext, cmd: vk::CommandBuffer) {
    ctx.device.end_command_buffer(cmd).unwrap();

    let buffers = [cmd];
    let submit = vk::SubmitInfo::default()
        .command_buffers(&buffers);

    // TODO: batch submits perhaps?
    ctx.device.queue_submit(ctx.queue, & [submit], vk::Fence::null()).unwrap();
    ctx.device.device_wait_idle().unwrap();
}

#[cfg(debug_assertions)]
mod dynamically_loaded {
    use std::{borrow::Cow, io::Read, path::PathBuf};

    fn load_from_folder(folder: &str, value: &str) -> Option<Cow<'static, [u8]>> {
        log::debug!("load '{}' dynamically", value);
        let manifest_dir = env!("CARGO_MANIFEST_DIR");
        let mut path = PathBuf::from(manifest_dir);
        path.push(folder);
        path.push(value);
        
        let mut file = std::fs::File::open(path).ok()?;
        
        let mut vec = Vec::<u8>::new();
        file.read_to_end(&mut vec).ok()?;
        Some(Cow::Owned(vec))
    }


    pub fn load_compiled_shader(value: &str) -> Option<Cow<'static, [u8]>> {
        load_from_folder("compiled_shaders", value)
    }

    pub fn load_material_texture(value: &str) -> Option<Cow<'static, [u8]>> {
        load_from_folder("materials", value)
    }

    pub fn load_model(value: &str) -> Option<Cow<'static, [u8]>> {
        load_from_folder("models", value)
    }
}

#[cfg(not(debug_assertions))]
mod statically_loaded {
    use std::{borrow::Cow};

    static COMPILED_SHADERS: include_dir::Dir = include_dir::include_dir!("$CARGO_MANIFEST_DIR/compiled_shaders");
    static MATERIALS: include_dir::Dir = include_dir::include_dir!("$CARGO_MANIFEST_DIR/materials");
    static MODELS: include_dir::Dir = include_dir::include_dir!("$CARGO_MANIFEST_DIR/models");

    pub fn load_compiled_shader(value: &str) -> Option<Cow<'static, [u8]>> {
        log::debug!("load '{}' statically", value);
        COMPILED_SHADERS.get_file(value).map(|x| Cow::Borrowed(x.contents()))
    }

    pub fn load_material_texture(value: &str) -> Option<Cow<'static, [u8]>> {
        log::debug!("load '{}' statically", value);
        MATERIALS.get_file(value).map(|x| Cow::Borrowed(x.contents()))
    }

    pub fn load_model(value: &str) -> Option<Cow<'static, [u8]>> {
        log::debug!("load '{}' statically", value);
        MODELS.get_file(value).map(|x| Cow::Borrowed(x.contents()))
    }
}

#[cfg(debug_assertions)]
pub use dynamically_loaded::*;


#[cfg(not(debug_assertions))]
pub use statically_loaded::*;