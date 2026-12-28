
use lye::vk;
use gpu_allocator::vulkan::{Allocation, Allocator};
use crate::context::GraphicsContext;

pub struct SparseBuffer {
    pub buffer: vk::Buffer,
    pub allocations: Vec<(u64, Allocation)>,
    pub address: u64,
    pub requirements: vk::MemoryRequirements,
    pub size: usize,
}

impl SparseBuffer {
    pub unsafe fn destroy(self, device: &lye::Device, allocator: &mut Allocator) {
        device.destroy_buffer(self.buffer, None);
        // allocator.free(self.allocation).unwrap();
    }

    // TODO: instead of doing this, we might want to implement traits + generics for buffer allocations
    // something like Buffer::<BackingStore, Allocator>, where BackingStore is either a Contiguous allocation or a Sparse allocation
    // and where Allocator is either the Contiguous allocator or the SubBufferAllocator 
    // this would allow customizing buffer allocation and backing allocation behaviour a lot neater than separating them to different structs and passing the params to function like we do rn 
    pub unsafe fn make_sure_allocated_blocks_sub_buffer_allocation(&mut self, sub_buffer_allocation: &super::SubBufferAllocation, allocator: &mut Allocator, device: &lye::Device, queue: vk::Queue) {
        self.make_sure_allocated_blocks_in_range(sub_buffer_allocation.start_byte_offset as u64, sub_buffer_allocation.byte_size as u64, allocator, device, queue);
    }

    pub unsafe fn make_sure_allocated_blocks_in_range(&mut self, offset: u64, size: u64, allocator: &mut Allocator, device: &lye::Device, queue: vk::Queue) {
        assert!(offset + size <= self.size as u64, "offset and size cannot be greater than total buffer length");


        let block_size = self.requirements.alignment;
        let block_start = offset / block_size;
        let block_count = size.div_ceil(block_size);

        let mut unallocated_block_indices = Vec::<u64>::new();

        // O(|n^2|) yep yep
        for block_index in block_start..block_count {
            let block_at_index_is_allocated = self.allocations.iter().any(|(allocated_block_index, _)| *allocated_block_index == block_index);
        
            if !block_at_index_is_allocated {
                unallocated_block_indices.push(block_index);
            }
        }

        let mut new_requirements_with_correct_block_size = self.requirements;
        new_requirements_with_correct_block_size.size = block_size;

        let mut sparse_memory_binds = Vec::<vk::SparseMemoryBind>::new();

        for unallocated_block_index in unallocated_block_indices {
            let allocation = allocator
                .allocate(&gpu_allocator::vulkan::AllocationCreateDesc {
                    name: &format!("sprase buffer block allocation"),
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
        device.queue_wait_idle(queue).unwrap();
    }
    
    pub fn null() -> SparseBuffer {
        Self {
            buffer: vk::Buffer::null(),
            allocations: Default::default(),
            requirements: vk::MemoryRequirements::default(),
            address: 0,
            size: 0,
        }
    }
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
        buffer,
        allocations: Vec::default(),
        address,
        size,
        requirements,
    }
}