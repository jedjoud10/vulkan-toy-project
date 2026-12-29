
use lye::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};
use crate::context::GraphicsContext;

pub struct SparseBuffer {
    pub buffer: vk::Buffer,
    pub allocations: Vec<(u64, Allocation)>,
    pub address: u64,
    pub size: usize,
    pub block_size: u64,
    pub memory_type_bits: u32,
}

impl SparseBuffer {
    pub unsafe fn destroy(self, device: &lye::Device, allocator: &mut Allocator) {
        device.destroy_buffer(self.buffer, None);

        for (_, allocation) in self.allocations {
            allocator.free(allocation).unwrap();
        }
    }

    // TODO: instead of doing this, we might want to implement traits + generics for buffer allocations
    // something like Buffer::<BackingStore, Allocator>, where BackingStore is either a Contiguous allocation or a Sparse allocation
    // and where Allocator is either the Contiguous allocator or the SubBufferAllocator 
    // this would allow customizing buffer allocation and backing allocation behaviour a lot neater than separating them to different structs and passing the params to function like we do rn 
    pub unsafe fn make_sure_allocated_blocks_sub_buffer_allocation(&mut self, sub_buffer_allocation: &super::SubBufferAllocation, allocator: &mut Allocator, device: &lye::Device, queue: vk::Queue, cmd: vk::CommandBuffer) {
        self.make_sure_allocated_blocks_in_range(sub_buffer_allocation.start_byte_offset as u64, sub_buffer_allocation.byte_size as u64, allocator, device, queue, cmd);
    }

    pub unsafe fn make_sure_allocated_blocks_in_range(&mut self, offset: u64, size: u64, allocator: &mut Allocator, device: &lye::Device, queue: vk::Queue, cmd: vk::CommandBuffer) {
        assert!(offset + size <= self.size as u64, "offset and size cannot be greater than total buffer length");


        let block_size = self.block_size;
        // dbg!(block_size);
        let block_start = offset / block_size;
        let block_count = size.div_ceil(block_size);
        // dbg!(block_count);
        let mut unallocated_block_indices = Vec::<u64>::new();

        // O(|n^2|) yep yep
        for block_index in block_start..(block_start+block_count) {
            // dbg!(block_index);
            let block_at_index_is_allocated = self.allocations.iter().any(|(allocated_block_index, _)| *allocated_block_index == block_index);
            // dbg!(block_at_index_is_allocated);
            

            if !block_at_index_is_allocated {
                unallocated_block_indices.push(block_index);
            }
        }

        // dbg!(unallocated_block_indices.len());

        // no need to bind anything, we already have the backing pages
        if unallocated_block_indices.is_empty() {
            return;
        }

        let new_requirements_with_correct_block_size = vk::MemoryRequirements::default()
            .alignment(self.block_size)
            .size(self.block_size)
            .memory_type_bits(self.memory_type_bits);

        let mut sparse_memory_binds = Vec::<vk::SparseMemoryBind>::new();

        for unallocated_block_index in unallocated_block_indices {
            let allocation = allocator
                .allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
                    name: &format!("sparse buffer block allocation"),
                    requirements: new_requirements_with_correct_block_size,
                    linear: true,
                    allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
                    location: gpu_allocator::MemoryLocation::GpuOnly,
                })
                .unwrap();

            let sprase_buffer_memory_bind_info = vk::SparseMemoryBind::default()
                .size(block_size)
                .memory(allocation.memory())
                .memory_offset(allocation.offset())
                .resource_offset(block_size * unallocated_block_index)
                .flags(vk::SparseMemoryBindFlags::empty());

            sparse_memory_binds.push(sprase_buffer_memory_bind_info);

            self.allocations.push((unallocated_block_index, allocation));
        }

        let buffer_bind = vk::SparseBufferMemoryBindInfo::default().buffer(self.buffer).binds(&sparse_memory_binds);
        let buffer_binds = [buffer_bind];

        let bind_info = vk::BindSparseInfo::default()
            .buffer_binds(&buffer_binds);
        let bind_infos = [bind_info];

        // TODO: batch this up and use semaphores instead of waiting on the queue
        device.queue_bind_sparse(queue, &bind_infos, vk::Fence::null()).expect("could not bind sparse buffer allocations");
        // let command_buffers = [cmd];
        // let stage_flags = [vk::PipelineStageFlags::ALL_COMMANDS];
        // let submit = vk::SubmitInfo::default().command_buffers(&command_buffers).signal_semaphores(&[]).wait_dst_stage_mask(&stage_flags).wait_semaphores(&[]);
        // let submits = [submit];
        // device.queue_submit(queue, &submits, vk::Fence::null()).unwrap();
        // device.queue_wait_idle(queue).unwrap();
    }
    
    pub fn null() -> SparseBuffer {
        Self {
            buffer: vk::Buffer::null(),
            allocations: Default::default(),
            memory_type_bits: 0,
            block_size: 0,
            address: 0,
            size: 0,
        }
    }
}


pub unsafe fn create_sparse_partially_resident_buffer_super(
    ctx: &GraphicsContext,
    size: usize,
    name: &str,
) -> SparseBuffer {
    create_sparse_partially_resident_buffer(&ctx.device, &ctx.debug_marker, size, name)
}

pub unsafe fn create_sparse_partially_resident_buffer(
    device: &lye::Device,
    debug_marker: &crate::debug::DebugMarker,
    size: usize,
    name: &str,
) -> SparseBuffer {
    let flags: vk::BufferUsageFlags = 
        vk::BufferUsageFlags::TRANSFER_DST |
        vk::BufferUsageFlags::TRANSFER_SRC |
        vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS |
        vk::BufferUsageFlags::STORAGE_BUFFER |
        vk::BufferUsageFlags::UNIFORM_BUFFER |
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR |
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR |
        vk::BufferUsageFlags::VERTEX_BUFFER |
        vk::BufferUsageFlags::INDEX_BUFFER |
        vk::BufferUsageFlags::INDIRECT_BUFFER;

    let bytes_formatted = bytesize::ByteSize::b(size as u64);
    log::trace!("creating buffer '{}' ({})", name, bytes_formatted.display().si());
    let buffer_create_info = vk::BufferCreateInfo::default()
        .flags(vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY | vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
        .usage(flags)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .size(size as u64);

    // TODO: use a user-side sub-allocator for buffers to avoid doing the expensive API call
    let buffer = device.create_buffer(&buffer_create_info, None).unwrap();

    crate::debug::set_object_name(buffer, debug_marker, name);

    // alignment is the sparse block granularity size
    let mut requirements = device.get_buffer_memory_requirements(buffer);
    requirements.alignment = requirements.alignment.max(super::MIN_BUFFER_ALIGNMENT); 
    

    let info = vk::BufferDeviceAddressInfo::default()
        .buffer(buffer);
    let address = device.get_buffer_device_address(&info);

    SparseBuffer {
        block_size: requirements.alignment,
        memory_type_bits: requirements.memory_type_bits,
        buffer,
        allocations: Vec::default(),
        address,
        size,
    }
}

pub unsafe fn write_with_scratch_buffer_safer_sparse_tmp(
    ctx: &GraphicsContext,
    cmd: vk::CommandBuffer,
    scratch_buffer: &mut super::ScratchBuffer,
    bytes: &[u8],
    buffer: &SparseBuffer,
    offset: u64,
) {
    if bytes.is_empty() {
        return;
    }

    assert!((bytes.len() as u64 + offset) <= buffer.size as u64, "writing {} bytes at offset {} would overrun buffer of size {}", bytes.len(), offset, buffer.size);

    super::write_with_scratch_buffer(ctx, cmd, scratch_buffer, bytes, buffer.buffer, offset);
}