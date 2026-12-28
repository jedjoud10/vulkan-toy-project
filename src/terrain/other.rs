

use crate::octree::Node;

pub struct Chunk {    
    pub persistent_mesh_instance_key: Option<slotmap::DefaultKey>,
    pub pending_destruction: Option<super::PersistentChunkRendererInstance>,
    pub data: Option<Vec<f32>>,
    pub collider_handle: Option<rapier3d::prelude::ColliderHandle>,
}

// xyz is position, w is scale
// local to world: `p*r.w + r.xyz` where `r` is the result and `p` is the local voxel
pub fn get_chunk_world_position_and_scale(node: &Node) -> vek::Vec4<f32> {
    let chunk_position = node.position().as_::<f32>();
    let chunk_size = node.size();
    let chunk_scale = chunk_size as f32 / super::CHUNK_SIZE as f32;
    
    chunk_position.with_w(chunk_scale)
}
