use ash::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};
use crate::{buffer, others, pipeline::{self, PerFrameUniformData}, query_pool_statistics, context::GraphicsContext, texture, texture_3d};

// TODO: how do we store? "readback callbacks" or simply readbacks for data stored in the per-frame-data?. We can store a list of <Box dyn FnOnce> but that might be inneficient
// TODO: rename this, as `PerFrameData` is misleading. This is not tied to the frame or anything frame/swapchain/surface-related. It is just a ring-buffer, a way to upload/download data to/from the GPU while it executes previous commands
// It behaves like an "async interface" to the GPU
pub struct PerFrameData {
    pub main_descriptor_set: vk::DescriptorSet,
    pub end_fence: vk::Fence,
    pub cmd: vk::CommandBuffer,    
    pub query_pool: vk::QueryPool,
    pub pipeline_statistics_query_pool: vk::QueryPool,
    pub scratch_buffer: Option<buffer::ScratchBuffer>,
    pub present_complete_semaphore: Option<vk::Semaphore>,

    /*
    pub chunk_generation: crate::terrain::PerFrameChunkGenerationData,
    pub present_complete_semaphore: Option<vk::Semaphore>,

    let readback_buffer = buffer::create_buffer_with_location_with_flags_super(ctx, size_of::<u32>() * 10, "debug readback buffer", vk::BufferUsageFlags::STORAGE_BUFFER, gpu_allocator::MemoryLocation::GpuToCpu);
    crate::terrain::PerFrameChunkGenerationData::create(ctx),
     */
}

impl PerFrameData {
    pub unsafe fn create_per_frame_data(
        device: &ash::Device,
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
            scratch_buffer: Some(buffer::ScratchBuffer::new(device, allocator, debug_marker)),
        }
    }
    
    pub unsafe fn destroy_everything(self, device: &ash::Device, cmd_pool: vk::CommandPool, allocator: &mut Allocator) {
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

        self.scratch_buffer.unwrap().destroy(device, allocator);
    }
}


// TODO: add a way to detect if we have allocated MORE than the total allowed number of descriptors for each type
pub struct PerFrameAllocator {
    pub data: Vec<vk::DescriptorImageInfo>,
}

impl PerFrameAllocator {
    pub fn new() -> Self {
        Self {
            data: Vec::default()
        }
    }
    
    pub(crate) fn push(&mut self, image_view: vk::ImageView) -> u32 {
        let idx = self.data.len();
        self.data.push(vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL).image_view(image_view));
        idx as u32
    }
    
    pub(crate) fn current(&self) -> u32 {
        self.data.len() as u32
    }

    pub fn to_descriptor_bindings<'a>(&'a self, desc_set: vk::DescriptorSet, _type: vk::DescriptorType, dst_binding: u32) -> vk::WriteDescriptorSet<'a> {
        vk::WriteDescriptorSet::default()
            .descriptor_count(self.data.len() as u32)
            .descriptor_type(_type)
            .dst_binding(dst_binding)
            .dst_set(desc_set)
            .image_info(&self.data)
    }
}