
use std::sync::{Arc, Barrier, Weak};

use lye::{vk};
use gpu_allocator::vulkan::Allocator;

use crate::{buffer, context::GraphicsContext};

// contains an 4x4x4 volume of chunks
// indexed using utils::offset_to_index(offset, 4)
pub struct PerFrameChunkGenerationData {
    pub readback_voxel_image: crate::texture_3d::Texture3D,
    pub readback_voxel_buffer: Arc<buffer::Buffer>,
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

        let readback_voxel_buffer = Arc::new(readback_voxel_buffer);
        let clone = readback_voxel_buffer.clone();

        // TODO: ideally this wouldn't be stored here but rather in a "readback" struct or area in the PerFrameData
        // we don't want to spool up threads for separate types of readback, they're all linked to the frame in flight anyways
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

            readback_request_tx,
        }
    }

    pub unsafe fn destroy(self, device: &lye::Device, cmd_pool: vk::CommandPool, allocator: &mut Allocator) {
        self.readback_voxel_image.destroy(device, allocator);
        // self.readback_voxel_buffer.destroy(device, allocator);
        self.multi_chunk_buffer.destroy(device, allocator);
        todo!()
    }
}

pub fn try_readback_gpu_voxels(data: &mut PerFrameChunkGenerationData, async_mesher: &super::AsyncMesher) {
    if let Some(nodes) = data.pending_chunk_node_requests.take() {
        // fetch data from buffer which was copied into last time
        // by now, the compute and copy should have finished
        // let buffer = &data.readback_voxel_buffer;
        // let bytes = buffer.allocation.mapped_slice().unwrap();
        // let multi_chunk_densities = bytemuck::cast_slice::<u8, f32>(bytes);
        // assert_eq!(multi_chunk_densities.len(), super::MULTI_CHUNK_TEXTURE_VOLUME); 

        let sender = data.readback_request_tx.clone();
        let sender2 = async_mesher.meshing_request_tx.clone();

        sender.send(ReadbackRequest {
            nodes, meshing_request_tx: sender2,

            // TODO: technically there is a way to avoid this memory copy by getting the worker thread to read directly off of `buffer.allocation.mapped_slice`
            // we need to implement a barrier between the job readback thread and the per frame data context acquire code that WAITS on the barrier right before we wait for the fence. CPU <-> GPU synchronization... ough... my head...
            // multi_chunk_densities: multi_chunk_densities.to_vec()
        }).unwrap();
    }
}

fn handle_readback_multi_chunk_data(request: ReadbackRequest, buffer: &buffer::Buffer) {
    let ReadbackRequest {
        nodes,
        meshing_request_tx,
        // multi_chunk_densities
    } = request;


    let bytes = buffer.allocation.mapped_slice().unwrap();
    let multi_chunk_densities = bytemuck::cast_slice::<u8, f32>(bytes);
    assert_eq!(multi_chunk_densities.len(), super::MULTI_CHUNK_TEXTURE_VOLUME); 
   
    let meshing_request_tx = meshing_request_tx.clone();

    let i = std::time::Instant::now();
    let chunk_count = nodes.len();
    for (i, node) in nodes.into_iter().enumerate() {
        let multi_chunk_chunk_offset = crate::utils::index_to_offset(i, 4);
        let multi_chunk_texture_page_start = multi_chunk_chunk_offset * super::CHUNK_SIZE_WITH_PADDING;

        // TODO: instead of re-creating the density buffer every time, what if we have a mutable reference to the underlying chunk's buffer (if any) that we update instead?
        let mut densities = vec![0f32; super::CHUNK_VOLUME];

        // the data in multi_chunk_densities is not chunk contiguous, we must remap and copy it ourselves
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