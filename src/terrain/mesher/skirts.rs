use vek::Clamp;
use crate::terrain::mesher::utils::FORWARD_2D;

use super::*;
use super::utils;

// this uses the +2 padding because we need to store an extra vertex per-skirt face (to handle the *literal* edge case)
pub const SKIRT_SIZE: usize = CHUNK_SIZE_WITH_PADDING;
pub const SKIRT_FACE: usize = SKIRT_SIZE*SKIRT_SIZE;

// there are three types of skirt vertices
// middle: vertices in the "x,y in [1..SKIRT_SIZE)" area in the middle of the skirt 
// edge: vertices on the literal edge of the skirt boundary. "x,y in [1..SKIRT_SIZE) where one of x,y is set to 0 or (SKIRT_SIZE-1)"
// corner: corner vertices of the chunk, only a maximum of 8 could exist at a time "(x,y) in { (0,0), (SKIRT_SIZE-1, 0), (0, SKIRT_SIZE-1), (SKIRT_SIZE-1, SKIRT_SIZE-1)  }" 
struct VertexToSpawn {
    use_world_position: bool,
    world_position: vek::Vec3<f32>,
    normal: vek::Vec3<f32>,
    inner_offset: vek::Vec3<f32>,
    forced: bool,
}

#[derive(Clone, Copy)]
struct VertexSpawningData<'a> {
    densities: &'a [f32],
    normal_lookup: &'a [vek::Vec3<f32>],
    direction: u32,
    negative: bool,
    missing: usize,
    relative: vek::Vec2<usize>,
    min_max_mask: vek::Vec4<bool>,
    precomputed_face_data: &'a SkirtFacePrecomputedData,
}

pub struct SkirtFacePrecomputedData {
    // contains SKIRT_SIZE x SKIRT_SIZE bits, one for each element the skirt plane
    within_theshold: fixedbitset::FixedBitSet,

    // store the voxel densities that we will sample in the skirt jobs as well
    skirt_densities: Vec<f32>,
}

// TODO: move the triplet (direction: u32, face: u32, negative: bool) to a custom structure as we can use a much more compact format and because we reuse the same triplets over and over
pub fn precompute_face_data(densities: &[f32], direction: u32, face: u32, negative: bool) -> SkirtFacePrecomputedData {
    let mut skirt_densities = vec![0f32; SKIRT_FACE];
    let mut negative_surface: fixedbitset::FixedBitSet = fixedbitset::FixedBitSet::with_capacity(SKIRT_FACE);
    for rx in 0..SKIRT_SIZE {
        for ry in 0..SKIRT_SIZE {
            let relative = vek::Vec2::new(rx, ry);

            let missing = if negative { 0 } else { CHUNK_SIZE_WITH_PADDING - 2 };

            let relative = relative.clamped(0, CHUNK_SIZE_WITH_PADDING - 1);
            let unoffsetted = utils::unflatten_from_face_relative(relative, missing, direction);
            let index = utils::offset_to_index(unoffsetted, CHUNK_SIZE_WITH_PADDING);
            let density = densities[index];

            let in_skirt_face_index = utils::offset_to_index_flat(relative, SKIRT_SIZE);

            skirt_densities[in_skirt_face_index] = density;
            negative_surface.set(in_skirt_face_index, density < 0f32);
        }
    }


    let mut within_theshold: fixedbitset::FixedBitSet = fixedbitset::FixedBitSet::with_capacity(SKIRT_FACE);
    let s = 4;
    for rx in 0..SKIRT_SIZE {
        for ry in 0..SKIRT_SIZE {
            let relative = vek::Vec2::new(rx, ry);
            let in_skirt_face_index = utils::offset_to_index_flat(relative, SKIRT_SIZE);

            let is_negative = negative_surface.contains(in_skirt_face_index);
            
            let mut positive_surface_is_near = false;

            for i in -s..=s {
                for j in -s..=s {
                    let offset = vek::Vec2::new(i, j);
                    let offsetted = relative.as_::<i32>() + offset;

                    if utils::is_within_range(offsetted, SKIRT_SIZE as u32) {
                        let in_skirt_face_index_2 = utils::offset_to_index_flat(offsetted.as_::<usize>(), SKIRT_SIZE);    
                        assert!(in_skirt_face_index_2 < SKIRT_FACE);
                        positive_surface_is_near |= !negative_surface.contains(in_skirt_face_index_2);
                    }
                }
            }

            if positive_surface_is_near && is_negative {                
                within_theshold.insert(in_skirt_face_index);
            }
        }
    }

    SkirtFacePrecomputedData {
        skirt_densities, within_theshold
    }
}


// TODO: implement this corner case
// https://github.com/jedjoud10/VoxelTerrain/blob/e949784031a0b32104f467e3c3d2138f54286dd4/Runtime/Mesher/Skirts/SkirtVertexJob.cs#L109-L127
fn create_corner(data: &VertexSpawningData) -> Option<VertexToSpawn> {
    return None;
    /*
    let missing2 = if data.negative { 0 } else { SKIRT_SIZE - 2 };
    let flatten2 = data.relative.clamped(0, SKIRT_SIZE - 2);
    let world_position = super::utils::unflatten_from_face_relative(flatten2, missing2, data.direction);

    let index = utils::offset_to_index(world_position, CHUNK_SIZE_WITH_PADDING);
    let density = data.densities[index];

    // technically I don't think we're supposed to do this. we need to check for the 2x2x2 cube surrounding this corner vertex and check if there are any sign crossings I think, unsure
    (density < 0f32) {

    }

    Some(
        VertexToSpawn { use_world_position: true, world_position, normal: vek::Vec3::one(), inner_offset: vek::Vec3::zero(), forced: false  }
    )
    */
}

fn create_skirt_sn_1d(data: &VertexSpawningData) -> Option<VertexToSpawn> {
    let VertexSpawningData { densities, direction, negative, relative, min_max_mask, normal_lookup, .. } = *data;



    let mask = vek::Vec2::new(min_max_mask.x || min_max_mask.z, min_max_mask.y || min_max_mask.w);
    let edge_direction_index = edge_dir_face_relative(mask, direction);
    let edge_direction = utils::FORWARD[edge_direction_index as usize];
    // log::trace!("{min_max_mask} {negative} {face} {direction} {}", edge_direction);
    
        
    let missing = if negative { 0 } else { CHUNK_SIZE_WITH_PADDING - 2 };

    let relative_old = relative;
    let relative = relative.clamped(0, CHUNK_SIZE_WITH_PADDING - 2);
    let world_position = utils::unflatten_from_face_relative(relative.as_::<f32>(), missing as f32, direction);

    let unoffsetted = utils::unflatten_from_face_relative(relative, missing, direction);
    // log::trace!("{} {}", unoffsetted - edge_direction.as_::<usize>(), unoffsetted);

    let p1_relative_offset: vek::Vec2<i32> = -(FORWARD_2D[face_relative_edge_dir_face_relative_2d(mask) as usize].as_::<i32>());
    let p2_relative_offset: vek::Vec2<i32> = vek::Vec2::broadcast(0i32);

    let p1_relative_offsetted = relative_old.as_::<i32>() + p1_relative_offset;
    let p2_relative_offsetted = relative_old.as_::<i32>();

    let p1_relative_offsetted_index = utils::offset_to_index_flat(p1_relative_offsetted.as_::<usize>(), SKIRT_SIZE);
    let p2_relative_offsetted_index = utils::offset_to_index_flat(p2_relative_offsetted.as_::<usize>(), SKIRT_SIZE);
    

    let p1_offsetted_index = utils::offset_to_index(unoffsetted - edge_direction.as_::<usize>(), CHUNK_SIZE_WITH_PADDING);
    let p2_offsetted_index = utils::offset_to_index(unoffsetted, CHUNK_SIZE_WITH_PADDING);
    
    // TODO: use precomputed skirt relative densities instead
    let d1 = densities[p1_offsetted_index];
    let d2 = densities[p2_offsetted_index];

    let force = data.precomputed_face_data.within_theshold.contains(p1_relative_offsetted_index) && data.precomputed_face_data.within_theshold.contains(p2_relative_offsetted_index);

    let n1 = normal_lookup[p1_offsetted_index];
    let n2 = normal_lookup[p2_offsetted_index];

    // force |= withinThreshold[VoxelUtils.PosToIndex2D(startPosition2D, VoxelUtils.SIZE) + withinThresholdFaceIndex];
    // force |= withinThreshold[VoxelUtils.PosToIndex2D(endPosition2D, VoxelUtils.SIZE) + withinThresholdFaceIndex];

    // log::trace!("{} {} {} {}", p1_offsetted_index, p2_offsetted_index, d1, d2);
    
    if (d1 < 0f32) ^ (d2 < 0f32) {
        // log::trace!("adding edge vertex");

        let factor = if SMOOTH {
            utils::unlerp(0f32, d1, d2)
        } else {
            0.5f32
        };

        let inner_offset = vek::Vec3::lerp(-edge_direction.as_::<f32>(), vek::Vec3::zero(), factor);

        Some(VertexToSpawn {
            use_world_position: true,
            world_position,
            normal: vek::Vec3::lerp(n1, n2, factor).normalized(),
            inner_offset,
            forced: false,
        })
        
    } else {
        force.then(|| {
            let inner_offset = -(edge_direction.as_::<f32>()) * 0.5f32;
            VertexToSpawn {
                use_world_position: true,
                world_position,
                normal: vek::Vec3::one(), // FIXME
                inner_offset,
                forced: true
            }
        })
    }
}

// https://github.com/jedjoud10/VoxelTerrain/blob/e949784031a0b32104f467e3c3d2138f54286dd4/Runtime/Utils/SkirtUtils.cs#L95-L140
fn edge_dir_face_relative(mask: vek::Vec2<bool>, face_normal: u32) -> u32 {
    assert!(face_normal < 3);

    // no two can be set, otherwise that means that this is a CORNER
    assert!(mask.x ^ mask.y);

    // Need to pick the "other" value that isn't at a boundary
    let mask = !mask;

    match (face_normal, mask.x, mask.y) {
        // X-normal plane
        (0, true, false) => 1, // Y
        (0, false, true) => 2, // Z
        
        // Y-normal plane
        (1, true, false) => 0, // X
        (1, false, true) => 2, // Z
        
        // Z-normal plane
        (2, true, false) => 0, // X
        (2, false, true) => 1, // Y

        _ => unreachable!()
    }
}

fn face_relative_edge_dir_face_relative_2d(mask: vek::Vec2<bool>) -> u32 {
    // no two can be set, otherwise that means that this is a CORNER
    assert!(mask.x ^ mask.y);

    // Need to pick the "other" value that isn't at a boundary
    let mask = !mask;

    match (mask.x, mask.y) {
        // X-normal plane
        (true, false) => 0, // Y
        (false, true) => 1, // Z

        _ => unreachable!()
    }
}

fn create_skirt_sn_2d(data: &VertexSpawningData) -> Option<VertexToSpawn> {
    let VertexSpawningData { direction, negative, relative, missing, densities, normal_lookup: normals_lookup, precomputed_face_data, .. } = *data;

    let mut force = true;

    // it is safe to subtract 1 here because we know both coordinates of x,y are > 0 because this is the "middle" vertex, not an edge nor a corner
    let relative_minus_one = relative - 1;
    let position = utils::unflatten_from_face_relative(relative_minus_one, missing, direction);

    let mut vertex = vek::Vec3::<f32>::zero();
    let mut normal = vek::Vec3::<f32>::zero();
    let mut forced_normal = vek::Vec3::<f32>::zero();
    
    let mut count = 0;

    // this is INSIDE cell, so offset is 1 and not the chunk size (we add the chunk offset position afterwards)
    let missing = if negative { 0 } else { 1 } as u32;
    
    for edge in 0..4 {
        let p1_relative_offset = utils::SKIRT_2D_EDGE_POSITIONS_0[edge];
        let p2_relative_offset = utils::SKIRT_2D_EDGE_POSITIONS_1[edge];

        let p1_relative_offsetted = relative_minus_one.as_::<u32>() + p1_relative_offset;
        let p2_relative_offsetted = relative_minus_one.as_::<u32>() + p2_relative_offset;

        let p1_relative_offsetted_index = utils::offset_to_index_flat(p1_relative_offsetted.as_::<usize>(), SKIRT_SIZE);
        let p2_relative_offsetted_index = utils::offset_to_index_flat(p2_relative_offsetted.as_::<usize>(), SKIRT_SIZE);
        
        let p1_offsetted = utils::unflatten_from_face_relative(p1_relative_offset, missing, direction);
        let p2_offsetted = utils::unflatten_from_face_relative(p2_relative_offset, missing, direction);

        let p1_offsetted_index = utils::offset_to_index(position + p1_offsetted.as_::<usize>(), CHUNK_SIZE_WITH_PADDING);
        let p2_offsetted_index = utils::offset_to_index(position + p2_offsetted.as_::<usize>(), CHUNK_SIZE_WITH_PADDING);
        

        // TODO: use precomputed skirt relative densities instead
        let d1 = densities[p1_offsetted_index];
        let d2 = densities[p2_offsetted_index];

        let n1 = normals_lookup[p1_offsetted_index];
        let n2 = normals_lookup[p2_offsetted_index];        

        // force |= withinThreshold[VoxelUtils.PosToIndex2D(startPosition2D, VoxelUtils.SIZE) + withinThresholdFaceIndex];
        // force |= withinThreshold[VoxelUtils.PosToIndex2D(endPosition2D, VoxelUtils.SIZE) + withinThresholdFaceIndex];
        force &= precomputed_face_data.within_theshold.contains(p1_relative_offsetted_index);
        force &= precomputed_face_data.within_theshold.contains(p2_relative_offsetted_index);
        // force &= d1 < 0f32 && d2 < 0f32;

        if (d1 < 0f32) ^ (d2 < 0f32) {
            let factor = utils::unlerp(0f32, d1, d2);
            vertex += vek::Vec3::lerp(p1_offsetted.as_::<f32>(), p2_offsetted.as_::<f32>(), factor);
            normal += vek::Vec3::lerp(n1, n2, factor);
            count += 1;
        }

        // force &= precomputed_face_data.within_theshold[p1_relative_offsetted_index] && precomputed_face_data.within_theshold[p2_relative_offsetted_index];
        forced_normal += vek::Vec3::lerp(n1, n2, 0.5f32);
    }
    
    if count > 0 {
        let inside_cell_offset = if SMOOTH {
            vertex / count as f32
        } else {
            let mut t = vek::Vec3::<f32>::one() * 0.5f32;
            t[direction as usize] = if negative { 0f32 } else { 1f32 };
            t
        };

        let inner_offset = inside_cell_offset - utils::unflatten_from_face_relative(vek::Vec2::new(1, 1), 0, direction).as_::<f32>();

        Some(VertexToSpawn {
            use_world_position: false,
            world_position: vek::Vec3::zero(),
            normal: normal.normalized(),
            inner_offset,
            forced: false,
        })
    } else {
        force.then(|| {
            let missing = if data.negative { 0f32 } else { 1f32 };
            let inner_offset_in_skirt_plane = super::utils::unflatten_from_face_relative(vek::Vec2::broadcast(-0.5f32), missing, data.direction);

            VertexToSpawn {
                use_world_position: false,
                world_position: vek::Vec3::zero(),
                normal: forced_normal.normalized(),
                inner_offset: inner_offset_in_skirt_plane,
                forced: true,
            }
        })
    }
}

pub fn skirt_vertices(precomputed_face_data: &SkirtFacePrecomputedData, densities: &[f32], normal_lookup: &[vek::Vec3<f32>], chunk_position: vek::Vec3<i32>, chunk_scale: f32, vertices: &mut Vec<vek::Vec3<f32>>, normals: &mut Vec<vek::Vec3<f32>>, skirt_lookup: &mut Vec<u32>, direction: u32, negative: bool, face: u32) {
    let missing = if negative { 0 } else { CHUNK_SIZE_WITH_PADDING - 3 }; 

    // this handles center vertices
    for rx in 0..SKIRT_SIZE {
        for ry in 0..SKIRT_SIZE {
            let relative = vek::Vec2::new(rx, ry);
            
            // mask to detect if we're dealing with an edge case or corner case
            let min_max_mask = vek::Vec4::new(relative.x, relative.y, relative.x, relative.y).cmpeq(&vek::Vec4::new(0, 0, SKIRT_SIZE-1, SKIRT_SIZE-1));
            let count = utils::as_bitmask(min_max_mask).count_ones();

            let data = VertexSpawningData {
                densities,
                direction,
                negative,
                missing,
                relative,
                min_max_mask,
                normal_lookup,
                precomputed_face_data,
            };

            let maybe_vertex = if count == 2 {
                // corner case!!!!
                create_corner(&data)
            } else if count == 1  {
                // edge case!!!
                // None
                create_skirt_sn_1d(&data)
            } else {
                // normal face case!!!
                create_skirt_sn_2d(&data)
            };

            let unoffsetted = utils::unflatten_from_face_relative(relative, missing, direction);

            // actually spawn the vertex if needed
            if let Some(VertexToSpawn { use_world_position, world_position, inner_offset, normal, forced }) = maybe_vertex {
                let local_vertex_position = if use_world_position {
                    world_position + inner_offset
                } else {
                    unoffsetted.as_::<f32>() + inner_offset
                };
                
                let index = vertices.len();
                let world_vertex_position = local_vertex_position * chunk_scale + chunk_position.as_::<f32>();
                vertices.push(world_vertex_position);
                normals.push(normal);
                
                skirt_lookup[utils::offset_to_index_flat(relative, SKIRT_SIZE)] = index as u32;
            }
        }
    }
}



pub fn skirt_quads(densities: &[f32], indices: &mut Vec<u32>, lookup: &[u32], face: u32, skirt_lookup: Vec<u32>, direction: u32, negative: bool) {
    let missing = if negative { 0 } else { SKIRT_SIZE - 2 }; 

    for looped in 0..2 {
        for rx in 0..(SKIRT_SIZE-1) {
            for ry in 0..(SKIRT_SIZE-1) {
                let relative = vek::Vec2::new(rx, ry);

                for axis in 0..3u32 {
                    // skip the axis of the face itself
                    // TODO: implement force mode
                    // if axis == direction { continue; }
    
                    if looped == 0 {
                        let pos = utils::unflatten_from_face_relative(relative, missing, direction);
                        let is_set = densities[utils::offset_to_index(pos, CHUNK_SIZE_WITH_PADDING)] < 0f32;

                        // normal skirt quads
                        check_edge(densities, indices, lookup, face, &skirt_lookup, pos, is_set, axis, negative, false);
                    } else if axis == direction {
                        let pos = utils::unflatten_from_face_relative(relative, missing, direction);
                        let is_set = densities[utils::offset_to_index(pos, CHUNK_SIZE_WITH_PADDING)] < 0f32;

                        // forced skirt quads, only if we are looking in the plane normal
                        check_edge(densities, indices, lookup, face, &skirt_lookup, pos, is_set, axis, negative, true);
                    }
                }
            }
        }
    } 
}

// https://github.com/jedjoud10/VoxelTerrain/blob/e949784031a0b32104f467e3c3d2138f54286dd4/Runtime/Mesher/Skirts/SkirtQuadJob.cs#L58-L114
fn check_edge(densities: &[f32], indices: &mut Vec<u32>, lookup: &[u32], face: u32, skirt_lookup: &[u32], pos: vek::Vec3<usize>, is_set: bool, axis: u32, negative: bool, force: bool) {


    if !force {
        let flip = !is_set;

        // next cell is the cell "forward" to the current cell based on axis
        let mut next_cell = pos;
        next_cell[axis as usize] += 1;


        // TODO: use precomputed skirt relative densities instead
        let next_cell_is_set = densities[utils::offset_to_index(next_cell, CHUNK_SIZE_WITH_PADDING)] < 0f32;
        if is_set != next_cell_is_set {
            let mut quad_vertex_indices: vek::Vec4::<u32> = vek::Vec4::broadcast(u32::MAX);
                
            // are these the perpendicular offsets value?
            let vertex_offsets: [vek::Vec3<usize>; 4] = utils::quad_vertex_offsets_for_axis_ccw_order_looking_from_positive_axis(axis);
                
            // inside quad local vertex index
            for index in 0..4 {
                // equivalent to (int3)((int3)unflattened + (int3)forward - math.int3(1)) + (int3)DirectionOffsetUtils.PERPENDICULAR_OFFSETS[index * 4 + i]
                let target = vertex_offsets[index].as_::<i32>() + next_cell.as_::<i32>() - 1;
    
                let looked_up_vertex_index = fetch_skirt_or_base_index(target, face, lookup, skirt_lookup);
    
                // TODO: handle skirt vertex index lookup here
                if let Some(looked_up_vertex_index) = looked_up_vertex_index {
                    quad_vertex_indices[index] = looked_up_vertex_index;
                }
            }
                
            // triangulate mode based on missing/duplicated vertices
            if let Some(quad_or_tri) = try_calculate_quads_or_tris(quad_vertex_indices) {
                utils::add_quads_or_tris(quad_or_tri, flip, indices);
            }
        }
    } else {
        let flip = negative;
        
        let mut next_cell = pos.as_::<i32>();
        if negative {
            next_cell[axis as usize] -= 1;
        } else {
            next_cell[axis as usize] += 1;
        }

        let mut quad_vertex_indices: vek::Vec4::<u32> = vek::Vec4::broadcast(u32::MAX);
                
        // are these the perpendicular offsets value?
        let vertex_offsets: [vek::Vec3<usize>; 4] = utils::quad_vertex_offsets_for_axis_ccw_order_looking_from_positive_axis(axis);
            
        // inside quad local vertex index
        for index in 0..4 {
            // equivalent to (int3)((int3)unflattened + (int3)forward - math.int3(1)) + (int3)DirectionOffsetUtils.PERPENDICULAR_OFFSETS[index * 4 + i]
            let target = vertex_offsets[index].as_::<i32>() + next_cell.as_::<i32>() - 1;

            let looked_up_vertex_index = fetch_skirt_or_base_index(target, face, lookup, skirt_lookup);

            // TODO: handle skirt vertex index lookup here
            if let Some(looked_up_vertex_index) = looked_up_vertex_index {
                quad_vertex_indices[index] = looked_up_vertex_index;
            }
        }
            
        // triangulate mode based on missing/duplicated vertices
        if let Some(quad_or_tri) = try_calculate_quads_or_tris(quad_vertex_indices) {
            utils::add_quads_or_tris(quad_or_tri, flip, indices);
        }
    }


}

// https://github.com/jedjoud10/VoxelTerrain/blob/e949784031a0b32104f467e3c3d2138f54286dd4/Runtime/Mesher/Skirts/SkirtQuadJob.cs#L32-L55
fn fetch_skirt_or_base_index(target: vek::Vec3<i32>, face: u32, lookup: &[u32], skirt_lookup_for_face: &[u32]) -> Option<u32> {
    // log::trace!("fetch: {target}");
    
    let direction = face % 3;
    let face_relative = utils::flatten_to_face_relative(target, direction);
    let other = target[direction as usize];

    if other < 0 || other > (CHUNK_SIZE_WITH_PADDING as i32 - 3) {
        // because the skirt vertices contain padding vertices on the very edge to be able to handle edge vertices and corner vertices
        // the entire indexing scheme is offset by 1 in the relative x,y
        let face_relative = face_relative + 1; 
        
        let face_relative = face_relative.clamped(0, SKIRT_SIZE as i32 - 1);
        let flat_relative_index = utils::offset_to_index_flat(face_relative.as_::<usize>(), SKIRT_SIZE);
        
        // log::trace!("skirt index: {}", skirt_lookup_for_face[flat_relative_index]);
        Some(skirt_lookup_for_face[flat_relative_index])
    } else {
        let mut target = target;

        // reconstruct the target because of the SkirtCopyVertexIndicesJob. it uses missing as CHUNK_SIZE_WITH_PADDING-3 instead of CHUNK_SIZE_WITH_PADDING-2
        target[direction as usize] = if face < 3  { 0 } else { CHUNK_SIZE_WITH_PADDING as i32 - 3 };

        let other = utils::try_offset_to_index(target.as_::<usize>(), CHUNK_SIZE_WITH_PADDING).map(|x| lookup[x]);
        // log::trace!("base index: {:?}", &other);
        

        other
    }
}

// https://github.com/jedjoud10/VoxelTerrain/blob/ecs/Runtime/Mesher/Skirts/SkirtQuadJob.cs
const DEDUPE_TRIS_THING: [vek::Vec3<i32>;6] = [
    vek::Vec3::<i32>::new(0, 2, 3), // x/y, discard y
    vek::Vec3::<i32>::new(0, 1, 3), // x/z, discard z
    vek::Vec3::<i32>::new(0, 1, 2), // x/w, discard w
    vek::Vec3::<i32>::new(0, 1, 3), // y/z, discard z
    vek::Vec3::<i32>::new(0, 1, 2), // y/w, discard w
    vek::Vec3::<i32>::new(0, 1, 2), // z/w, discard w
];

const IGNORE_SPECIFIC_VALUE_TRI: [vek::Vec3<i32>;4] = [
    vek::Vec3::<i32>::new(1, 2, 3), // discard x
    vek::Vec3::<i32>::new(0, 2, 3), // discard y
    vek::Vec3::<i32>::new(0, 1, 3), // discard z
    vek::Vec3::<i32>::new(0, 1, 2), // discard w
];

// Add quads/tris for stitched triangles (filling the gap between surface nets verts and copied verts)
// We NEED to have triangle fallback to handle the literal "edge" case (since there are only 3 vertices there)
// https://github.com/jedjoud10/VoxelTerrain/blob/e949784031a0b32104f467e3c3d2138f54286dd4/Runtime/Mesher/Skirts/SkirtQuadJob.cs#L161-L225
fn try_calculate_quads_or_tris(v: vek::Vec4::<u32>) -> Option<utils::QuadOrTri> {
    // log::trace!("v = {v}");

    // this checks which vertices are duplicate to which, and stores it in a bitmask
    // the trailing zeros of this bitmask are used to index into DEDUPE_TRIS_THING were we ignore one of the duplicate indices
    // this has been generated by ChatGPT in the original implementation
    let mut dupe_type: u32 = 0;
    dupe_type |= u32::from(v.x == v.y);
    dupe_type |= u32::from(v.x == v.z) << 1;
    dupe_type |= u32::from(v.x == v.w) << 2;
    dupe_type |= u32::from(v.y == v.z && v.x != v.y) << 3;
    dupe_type |= u32::from(v.y == v.w && v.x != v.y && v.z != v.y) << 4;
    dupe_type |= u32::from(v.z == v.w && v.x != v.z && v.y != v.z) << 5;

    // create a bitmask that compares the quad indices to the invalid indices (u32::MAX)
    let b4: vek::Vec4<bool> = v.cmpeq(&vek::Vec4::broadcast(u32::MAX));
    let bitmask = utils::as_bitmask(b4);

    // means that there are more than 2 duplicate verts, not possible?
    if dupe_type.count_ones() > 1 {
        return None;
    }

    // means that there are more than 2 invalid verts, not possible to create a tri nor a quad
    if bitmask.count_ones() > 1 {
        return None;
    }

    // if there's only a SINGLE invalid index, then consider it as an extra duplicate one (and create a triangle for the valid ones instead of a quad)
    if bitmask.count_ones() == 1 {
        // log::trace!("invalid index, fallbacking to try");
        let remapper = IGNORE_SPECIFIC_VALUE_TRI[bitmask.trailing_zeros() as usize].as_::<usize>();
        let uniques = vek::Vec3::new(v[remapper[0]], v[remapper[1]], v[remapper[2]]);

        return Some(
            utils::QuadOrTri::Tri(uniques)
        );
    }

    if dupe_type == 0 {
        // log::trace!("no duplicate verts, quad");
        if v.reduce_max() == u32::MAX {
            return None;
        }

        Some(
            utils::QuadOrTri::Quad(v)
        )
    } else {
        // log::trace!("duplicate verts, triangle");

        let remapper = DEDUPE_TRIS_THING[dupe_type.trailing_zeros() as usize].as_::<usize>();
        let uniques = vek::Vec3::new(v[remapper[0]], v[remapper[1]], v[remapper[2]]);

        if uniques.reduce_max() == u32::MAX {
            return None;
        }

        Some(
            utils::QuadOrTri::Tri(uniques)
        )
    }
}
