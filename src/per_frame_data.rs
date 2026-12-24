use std::{any::{Any, TypeId}, collections::HashMap};

use lye::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};
use crate::{buffer, others, pipeline::{self, PerFrameUniformData}, query_pool_statistics, context::GraphicsContext, texture, texture_3d};

// TODO: how do we store? "readback callbacks" or simply readbacks for data stored in the per-frame-data?. We can store a list of <Box dyn FnOnce> but that might be inneficient
// currently, this is stored using a type ID and a Box<dyn Any>
// TODO: rename this, as `PerFrameData` is misleading. This is not tied to the frame or anything frame/swapchain/surface-related. It is just a ring-buffer, a way to upload/download data to/from the GPU while it executes previous commands
// It behaves like an "async interface" to the GPU
pub struct PerFrameData {
    pub main_descriptor_set: vk::DescriptorSet,
    pub end_fence: vk::Fence,
    pub cmd: vk::CommandBuffer,    
    pub query_pool: vk::QueryPool,
    pub pipeline_statistics_query_pool: vk::QueryPool,
    pub scratch_buffer: buffer::ScratchBuffer,
    pub present_complete_semaphore: Option<vk::Semaphore>,
    pub other_data: HashMap<TypeId, Box<dyn Any + Sync + Send + 'static>>
}

impl PerFrameData {
    pub unsafe fn create_per_frame_data(
        device: &lye::Device,
        allocator: &std::sync::Mutex<gpu_allocator::vulkan::Allocator>,
        descriptor_pool: vk::DescriptorPool,
        command_pool: vk::CommandPool,
        main_descriptor_set_layout: vk::DescriptorSetLayout,
        debug_marker: &crate::debug::DebugMarker,
        create_present_complete_semaphore: bool,
    ) -> Self {
        let present_complete_semaphore = create_present_complete_semaphore.then(|| {
            device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .unwrap()    
        });
        
        let end_fence = device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap();
        log::info!("created semaphore and fence");

        let layouts = [main_descriptor_set_layout];
        let allocate_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        
        let main_descriptor_set = device.allocate_descriptor_sets(&allocate_info).unwrap()[0];
        crate::debug::set_object_name(main_descriptor_set, &debug_marker, "main descriptor set");
        log::info!("created bindless descriptor set");

        let cmd_buffer_create_info = vk::CommandBufferAllocateInfo::default()
            .command_buffer_count(1)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_pool(command_pool);
        let cmd = device
            .allocate_command_buffers(&cmd_buffer_create_info)
            .unwrap()[0];

        
        let query_pool = query_pool_statistics::create_query_pool(&device);
        let pipeline_statistics_query_pool = others::create_pipeline_stats_pool(&device);

        Self {
            present_complete_semaphore,
            end_fence,
            cmd,
            main_descriptor_set,
            query_pool,
            pipeline_statistics_query_pool,
            scratch_buffer: buffer::ScratchBuffer::new(device, allocator, debug_marker),
            other_data: HashMap::new()
        }
    }
    
    pub unsafe fn destroy_everything(self, device: &lye::Device, cmd_pool: vk::CommandPool, allocator: &mut Allocator) {
        if let Some(sem) = self.present_complete_semaphore {
            device.destroy_semaphore(sem, None);
        } 

        device.destroy_fence(self.end_fence, None);
        log::info!("destroyed semaphore and fences frame data");            

        device.free_command_buffers(cmd_pool, &[self.cmd]);
        log::info!("destroyed cmd buffer frame data");          

        device.destroy_query_pool(self.query_pool, None);
        device.destroy_query_pool(self.pipeline_statistics_query_pool, None);
        log::info!("destroyed query pools frame data");

        self.scratch_buffer.destroy(device, allocator);
    }
}

pub type BindlessImageAllocator = PerFrameAllocator<vk::DescriptorImageInfo>;

// TODO: we do not even need this, as we have buffer device address
pub type BindlessBufferAllocator = PerFrameAllocator<vk::DescriptorBufferInfo>;


// TODO: add a way to detect if we have allocated MORE than the total allowed number of descriptors for each type
pub struct PerFrameAllocator<T: WriteToWriteDescriptorSet> {
    pub data: Vec<T>,
}

pub trait WriteToWriteDescriptorSet: Sized {
    type InputType;
    
    fn create<'a>(slice: &'a [Self], desc_set: vk::DescriptorSet, _type: vk::DescriptorType, dst_binding: u32) -> vk::WriteDescriptorSet<'a>;   
    fn from_inner(inner: Self::InputType) -> Self;
}

impl WriteToWriteDescriptorSet for vk::DescriptorImageInfo {
    type InputType = vk::ImageView;

    fn create<'a>(slice: &'a [vk::DescriptorImageInfo], desc_set: vk::DescriptorSet, _type: vk::DescriptorType, dst_binding: u32) -> vk::WriteDescriptorSet<'a> {
        vk::WriteDescriptorSet::default()
            .descriptor_count(slice.len() as u32)
            .image_info(slice)
            .descriptor_type(_type)
            .dst_binding(dst_binding)
            .dst_set(desc_set)
    }
    
    fn from_inner(inner: Self::InputType) -> Self {
        vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::GENERAL)
            .image_view(inner)
            .sampler(vk::Sampler::null())
    }
}

impl WriteToWriteDescriptorSet for vk::DescriptorBufferInfo {
    type InputType = vk::Buffer;

    fn create<'a>(slice: &'a [vk::DescriptorBufferInfo], desc_set: vk::DescriptorSet, _type: vk::DescriptorType, dst_binding: u32) -> vk::WriteDescriptorSet<'a> {
        vk::WriteDescriptorSet::default()
            .descriptor_count(slice.len() as u32)
            .buffer_info(slice)
            .descriptor_type(_type)
            .dst_binding(dst_binding)
            .dst_set(desc_set)
    }
    
    fn from_inner(inner: Self::InputType) -> Self {
        vk::DescriptorBufferInfo::default()
            .buffer(inner)
            .offset(0)
            .range(vk::WHOLE_SIZE)
    }
}

impl<T: WriteToWriteDescriptorSet> PerFrameAllocator<T> {
    pub fn new() -> Self {
        Self {
            data: Vec::default()
        }
    }
    
    pub(crate) fn push(&mut self, data: T::InputType) -> u32 {
        let idx = self.data.len();
        self.data.push(T::from_inner(data));
        idx as u32
    }
    
    pub(crate) fn current(&self) -> u32 {
        self.data.len() as u32
    }

    pub fn to_descriptor_bindings<'a>(&'a self, desc_set: vk::DescriptorSet, _type: vk::DescriptorType, dst_binding: u32) -> vk::WriteDescriptorSet<'a> {
        T::create(self.data.as_slice(), desc_set, _type, dst_binding)
    }
}