
use std::sync::{Arc, Barrier, Mutex, Weak};

use lye::{vk};
use gpu_allocator::vulkan::Allocator;

use crate::{buffer, context::GraphicsContext};

// contains an 4x4x4 volume of chunks
// indexed using utils::offset_to_index(offset, 4)
pub struct PerFrameChunkGenerationData {
    pub readback_voxel_image: crate::texture_3d::Texture3D,
    pub readback_voxel_buffer: buffer::Buffer,
    pub cpu_readback_data: Arc<Mutex<Vec<f32>>>,
    pub multi_chunk_buffer: buffer::Buffer,
    pub pending_chunk_node_requests: Option<Vec<crate::octree::Node>>,
    pub readback_request_tx: crossbeam::channel::Sender<ReadbackRequest>,
}

pub struct ReadbackRequest {
    pub nodes: Vec<super::Node>,
    // pub multi_chunk_densities: Vec<f32>,
    pub meshing_request_tx: crossbeam::channel::Sender<super::MeshingRequest>,
}

impl PerFrameChunkGenerationData {
    pub unsafe fn create(ctx: &GraphicsContext) -> Self {        
        let extent = vek::Extent3::<u32> {
            w: super::MULTI_CHUNK_TEXTURE_SIZE as u32,
            h: super::MULTI_CHUNK_TEXTURE_SIZE as u32,
            d: super::MULTI_CHUNK_TEXTURE_SIZE as u32,
        };

        let readback_voxel_image = crate::texture_3d::create_texture_3d(ctx, extent, vk::Format::R32_SFLOAT, None, "readback voxel image");
        let readback_voxel_buffer = crate::buffer::create_buffer_with_location_with_flags_super(ctx, size_of::<f32>() * super::MULTI_CHUNK_TEXTURE_VOLUME, "readback voxel buffer", vk::BufferUsageFlags::STORAGE_BUFFER, gpu_allocator::MemoryLocation::GpuToCpu);

        let multi_chunk_buffer = crate::buffer::create_buffer_gpu_default_flags(ctx, size_of::<vek::Vec4<f32>>() * super::NUM_MULTI_CHUNKS, "multi chunk buffer");

        let (readback_request_tx, readback_request_rx) = crossbeam::channel::unbounded::<ReadbackRequest>();

        let cpu_readback_data=  Arc::new(Mutex::new(vec![0f32; super::MULTI_CHUNK_TEXTURE_VOLUME]));
        let clone = cpu_readback_data.clone();

        // TODO: ideally this wouldn't be stored here but rather in a "readback" struct or area in the SubmissionSlot
        std::thread::spawn(move || {
            loop {            
                if let Ok(readback_request) = readback_request_rx.recv() {
                    handle_readback_multi_chunk_data(readback_request, &clone)
                }
            }
        });

        Self {
            readback_voxel_image,
            readback_voxel_buffer,
            multi_chunk_buffer,
            pending_chunk_node_requests: None,
            cpu_readback_data,
            readback_request_tx,
        }
    }

    pub unsafe fn destroy(self, device: &lye::Device, cmd_pool: vk::CommandPool, allocator: &mut Allocator) {
        self.readback_voxel_image.destroy(device, allocator);
        self.readback_voxel_buffer.destroy(device, allocator);
        self.multi_chunk_buffer.destroy(device, allocator);
    }
}

pub fn try_readback_gpu_voxels(data: &mut PerFrameChunkGenerationData, async_mesher: &super::AsyncMesher) {
    if let Some(nodes) = data.pending_chunk_node_requests.take() {
        // fetch data from buffer which was copied into last time
        // by now, the compute and copy have finished

        let bytes = data.readback_voxel_buffer.allocation.mapped_slice().unwrap();
        let multi_chunk_densities = bytemuck::cast_slice::<u8, f32>(bytes);
        assert_eq!(multi_chunk_densities.len(), super::MULTI_CHUNK_TEXTURE_VOLUME); 
        
        // TODO(optimize): technically there is a way to avoid this memory copy by getting the worker thread to read directly off of `buffer.allocation.mapped_slice`
        // can use timeline semaphores to tell the thread to wait up until the GPU async submission was submitted and finished so that it can read the buffer directly off in the worker thread(s)
        let mut cpu = data.cpu_readback_data.lock().unwrap();
        cpu.copy_from_slice(multi_chunk_densities);

        let sender = data.readback_request_tx.clone();
        let meshing_request_tx = async_mesher.meshing_request_tx.clone();

        // TODO(cleanup): the only reason we have a dedicated worker thread is because the `handle_readback_multi_chunk_data` takes a significant amount of time (30ms) when we read back a lot of chunks
        data.readback_request_tx.send(ReadbackRequest {
            nodes, meshing_request_tx,
        }).unwrap();
    }
}

// TODO(optimize): optimize this, it is very slow in the worst case (30ms for 64 chunks) and still too slow in the best case (0.5ms for 1 chunk)
// the main reasons why it is slow is because we are:
// 1. heap allocating the chunk's backing store instead of re-using pre-allocated stores (can be implemented using a free-list in the terrain manager)
// 2. super bad cache access. the data allocated in the multi-chunk-volume has a stride of 132 elements in one axis. a better indexing method would be to store a flat 1D texture (64 * (34 * 34 * 34)) 
// and encode the data within each chunk with a stride of 34 elements in one axis (making it layout compatible with the layout on the CPU).
// this would allow us to do a simple memcpy on the CPU instead of having to do the indirection access for loop below 
fn handle_readback_multi_chunk_data(request: ReadbackRequest, cpu: &Mutex<Vec<f32>>) {
    let ReadbackRequest {
        nodes,
        meshing_request_tx,
    } = request;


    let tmp = cpu.lock().unwrap();
    let multi_chunk_densities = &*tmp;   
    let meshing_request_tx = meshing_request_tx.clone();

    let i = std::time::Instant::now();
    let chunk_count = nodes.len();
    for (i, node) in nodes.into_iter().enumerate() {
        let multi_chunk_chunk_offset = crate::utils::index_to_offset(i, 4);
        let multi_chunk_texture_page_start = multi_chunk_chunk_offset * super::CHUNK_SIZE_WITH_PADDING;

        // TODO(optimize): instead of re-creating the density buffer every time, what if we have a mutable reference to the underlying chunk's buffer (if any) that we update instead? (point 1)
        let mut densities = vec![0f32; super::CHUNK_VOLUME];

        // the data in multi_chunk_densities is not chunk contiguous, we must remap and copy it ourselves (point 2)
        for j in 0..super::CHUNK_VOLUME {
            let voxel_position = crate::utils::index_to_offset(j, super::CHUNK_SIZE_WITH_PADDING);
            let multi_chunk_buffer_index = crate::utils::offset_to_index(multi_chunk_texture_page_start+voxel_position, super::MULTI_CHUNK_TEXTURE_SIZE);
            densities[j] = multi_chunk_densities[multi_chunk_buffer_index];
        }

        if let Err(err) = meshing_request_tx.send(super::MeshingRequest { node, data: densities }) {
            log::error!("send error: {err}");
        }
    }

    let a = std::time::Instant::now();
    let time_micros = (a-i).as_micros();

    // 0.5ms, that's pretty significant
    if time_micros > 500 {
        log::warn!("chunk density readback took {}us for {} chunks", time_micros, chunk_count);
    } 
}