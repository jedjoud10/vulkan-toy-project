use std::{any::{Any, TypeId}, collections::HashMap};

use lye::vk;
use gpu_allocator::vulkan::Allocator;
use crate::{buffer, others::self, query_pools, timeline_semaphore::TimelineSemaphore};

pub struct SubmissionContainer {
    pub slots: Vec<Option<SubmissionSlot>>,
    pub next_slot_to_take: usize,
    pub queue_family_index: u32,
    pub queue: vk::Queue,
}
impl SubmissionContainer {
    pub unsafe fn wait_and_destroy(self, device: &lye::Device, cmd_pool: vk::CommandPool, allocator: &mut gpu_allocator::vulkan::Allocator) {
        
        log::info!("waiting for all submission slot fences...");
        let fences = self.slots.iter().map(|x| x.as_ref().unwrap().end_fence).collect::<Vec<_>>();
        device
            .wait_for_fences(&fences, true, u64::MAX)
            .unwrap();

        for frame in self.slots.into_iter() {
            frame.unwrap().destroy_everything(&device, cmd_pool, allocator);
        }
    }

    // TODO: wuh? why do we need to destroy previous semaphores and re-create them? wuh?
    pub unsafe fn destroy_old_present_complete_semaphore_replace(&mut self, device: &lye::Device) {
        for frame in self.slots.iter_mut() {
            let frame = frame.as_mut().unwrap();
            
            if let Some(present_complete_semaphore) = frame.present_complete_semaphore {
                device.destroy_semaphore(present_complete_semaphore, None);
                frame.present_complete_semaphore = Some(device.create_semaphore(&Default::default(), None).unwrap());
            }
        }
    }

    pub fn take(&mut self) -> SubmissionSlot {
        self.slots[self.next_slot_to_take].take().unwrap()
    }

    pub fn give_back(&mut self, slot: SubmissionSlot) {
        self.slots[self.next_slot_to_take] = Some(slot);
        self.next_slot_to_take += 1;
        self.next_slot_to_take = self.next_slot_to_take % self.slots.len();
    }
    
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }
    
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = &mut SubmissionSlot> {
        self.slots.iter_mut().map(|x| x.as_mut().unwrap())
    }



    // TODO: how should we represent this? We can add a type to the context which specifies whether or not it is a windowed or headless context
    // this could allow us to just have `acquire` and `present` methods that use either a FrameInFlightInFlight type or Swapchhain type
    pub unsafe fn acquire_start_record(
        &mut self,
        device: &lye::Device
    ) -> SubmissionSlot {
        let mut slot = self.take();
        let end_fence = slot.end_fence;

        let signal_value = slot.timeline_semaphore.value();
        let semaphores = [*slot.timeline_semaphore];
        let values = [signal_value];
        let wait_info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        device.wait_semaphores(&wait_info, u64::MAX).unwrap();

        if let Err(err) = device.wait_for_fences(&[end_fence], true, u64::MAX) {
            panic!("wait on fence err: {:?}", err);
        }
        
        device.reset_fences(&[end_fence]).unwrap();

        let cmd = slot.cmd;
        let cmd_buffer_begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).unwrap();
        device.begin_command_buffer(cmd, &cmd_buffer_begin_info).unwrap();
        
        slot.scratch_buffer.begin_of_cmd_recording(self.queue_family_index, &device, cmd);

        slot
    }
    
    pub unsafe fn end_record_submit(&mut self, mut slot: SubmissionSlot, device: &lye::Device) {
        device.end_command_buffer(slot.cmd).unwrap();

        let timeline_semaphore = &mut slot.timeline_semaphore; 

        let signal_value = timeline_semaphore.next_value();

        let timeline_semaphores = [**timeline_semaphore];

        let cmd = slot.cmd;
        let wait_masks = [vk::PipelineStageFlags::ALL_COMMANDS];


        // https://github.com/pannapudi/myndgera/blob/main/src/vulkan/swapchain.rs
        let wait_semaphore_infos = [];
        let signal_semaphore_infos = [
            vk::SemaphoreSubmitInfo::default()
                .semaphore(**timeline_semaphore)
                .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .value(signal_value),
        ];

        let cmd_buffer_info = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit_info = vk::SubmitInfo2::default()
            .command_buffer_infos(&cmd_buffer_info)
            .signal_semaphore_infos(&signal_semaphore_infos)
            .wait_semaphore_infos(&wait_semaphore_infos);
        device
            .queue_submit2(self.queue, &[submit_info], slot.end_fence)
            .unwrap();

        self.give_back(slot);
    }
}

impl std::ops::Index<usize> for SubmissionContainer {
    type Output = SubmissionSlot;

    fn index(&self, index: usize) -> &Self::Output {
        self.slots[index].as_ref().unwrap()
    }
} 

impl std::ops::IndexMut<usize> for SubmissionContainer {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.slots[index].as_mut().unwrap()
    }
} 

pub unsafe fn create_submission_container(
    device: &lye::Device,
    debug_marker: &Option<lye::ext::debug_utils::Device>,
    command_pool: vk::CommandPool,
    descriptor_pool: vk::DescriptorPool,
    main_descriptor_set_layout: vk::DescriptorSetLayout,
    allocator: &std::sync::Mutex<gpu_allocator::vulkan::Allocator>,
    slots: usize,
    create_present_complete_semaphore: bool,
    queue: vk::Queue,
    queue_family_index: u32,
) -> SubmissionContainer {
    let slots = (0..(slots)).into_iter().map(|slot_index| {
        Some(SubmissionSlot::create_per_frame_data(
            device,
            allocator,
            descriptor_pool,
            command_pool,
            main_descriptor_set_layout,
            debug_marker,
            create_present_complete_semaphore,
            slot_index
        ))
    }).collect::<Vec<Option<SubmissionSlot>>>();

    SubmissionContainer {
        next_slot_to_take: 0,
        slots,
        queue_family_index,
        queue,
    }
}

// TODO: how do we store? "readback callbacks" or simply readbacks for data stored in the per-frame-data?. We can store a list of <Box dyn FnOnce> but that might be inneficient
// currently, this is stored using a type ID and a Box<dyn Any>
pub struct SubmissionSlot {
    pub main_descriptor_set: vk::DescriptorSet,
    pub end_fence: vk::Fence,
    pub cmd: vk::CommandBuffer,    
    pub query_pools: query_pools::GpuQueryPools,
    pub scratch_buffer: buffer::ScratchBuffer,
    pub present_complete_semaphore: Option<vk::Semaphore>,
    pub timeline_semaphore: TimelineSemaphore,
    pub slot_index: usize,
    pub other_data: HashMap<TypeId, Box<dyn Any + Sync + Send + 'static>>,
}

impl SubmissionSlot {
    pub unsafe fn create_per_frame_data(
        device: &lye::Device,
        allocator: &std::sync::Mutex<gpu_allocator::vulkan::Allocator>,
        descriptor_pool: vk::DescriptorPool,
        command_pool: vk::CommandPool,
        main_descriptor_set_layout: vk::DescriptorSetLayout,
        debug_marker: &crate::debug::DebugMarker,
        create_present_complete_semaphore: bool,
        slot_index: usize,
    ) -> Self {
        let present_complete_semaphore = create_present_complete_semaphore.then(|| {
           device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .unwrap()    
        });

        let timeline_semaphore = TimelineSemaphore::new(device, None);
        
        let end_fence = device.create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None).unwrap();
        log::info!("created semaphore and fence");

        let layouts = [main_descriptor_set_layout];
        let allocate_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(&layouts);
        
        let main_descriptor_set = device.allocate_descriptor_sets(&allocate_info).unwrap()[0];
        crate::debug::set_object_name(main_descriptor_set, debug_marker, "main descriptor set");
        log::info!("created bindless descriptor set");

        let cmd_buffer_create_info = vk::CommandBufferAllocateInfo::default()
            .command_buffer_count(1)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_pool(command_pool);
        let cmd = device
            .allocate_command_buffers(&cmd_buffer_create_info)
            .unwrap()[0];

        
        let query_pools = query_pools::GpuQueryPools::new(device);
        
        Self {
            timeline_semaphore,
            present_complete_semaphore,
            end_fence,
            cmd,
            main_descriptor_set,
            query_pools,
            scratch_buffer: buffer::ScratchBuffer::new(device, allocator, debug_marker),
            other_data: HashMap::new(),
            slot_index,
        }
    }

    pub unsafe fn destroy_everything(self, device: &lye::Device, cmd_pool: vk::CommandPool, allocator: &mut Allocator) {
        if let Some(sem) = self.present_complete_semaphore {
            device.destroy_semaphore(sem, None);
        } 

        self.timeline_semaphore.destroy(device);

        device.destroy_fence(self.end_fence, None);
        log::info!("destroyed semaphore and fences frame data");            

        device.free_command_buffers(cmd_pool, &[self.cmd]);
        log::info!("destroyed cmd buffer frame data");          

        self.query_pools.destroy(device);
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