use core::panic;
use std::{any::Any, collections::{HashMap, HashSet, VecDeque}};
use lye::vk;
use petgraph::{Graph, graph::NodeIndex, visit::EdgeRef};

// entire system is heavily inspired from phobos's task/render pass system
// https://github.com/jedjoud10/phobos-rs/blob/master/src/graph/pass_graph.rs

pub struct VirtualizedResources {   
    buffers: HashMap<VirtualBuffer, vk::Buffer>,
    images: HashMap<VirtualImage, PhysicalImage>,
}

impl VirtualizedResources {
    pub fn get_buffer(&self, buffer: VirtualBuffer) -> vk::Buffer {
        self.buffers[&buffer]
    }
    
    pub(crate) fn get_image(&self, image: VirtualImage) -> (vk::Image, vk::ImageView) {
        let PhysicalImage { image, image_view, .. } = self.images[&image];

        (image, image_view)
    }
}

pub type TaskCallback<U> = Box<dyn FnOnce(&crate::context::GraphicsContext, &mut crate::per_frame_data::PerFrameData, &VirtualizedResources, &U)>;

#[derive(Default)]
pub enum TaskType {
    #[default]
    Root,
    Compute,
    Transfer,
    Graphics,
    Present,
}

pub struct Task<U> {
    _type: TaskType,
    reads: Vec<VirtualResource>,
    writes: Vec<VirtualResource>,
    attachment_writes: Vec<(VirtualResource, vk::ImageLayout)>,
    callback: Option<TaskCallback<U>>,
}

impl<U> Default for Task<U>{
    fn default() -> Self {
        Self { _type: Default::default(), reads: Default::default(), writes: Default::default(), attachment_writes: Default::default(), callback: Default::default() }
    }
}


#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    None,
    Write,
    Read,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ResourceType {
    Buffer,
    Image,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct VirtualBuffer(pub &'static str);
impl Into<VirtualResource> for VirtualBuffer {
    fn into(self) -> VirtualResource {
        VirtualResource::Buffer(self)
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct VirtualImage(pub &'static str);
impl Into<VirtualResource> for VirtualImage {
    fn into(self) -> VirtualResource {
        VirtualResource::Image(self)
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum VirtualResource {
    Buffer(VirtualBuffer),
    Image(VirtualImage)
}

#[derive(Debug)]
struct TaskToTaskEdge {
    pub resource: VirtualResource,
    pub from: Access,
    pub to: Access,
}

pub struct ComputeTaskBuilder<U>(Task<U>);
impl<U> ComputeTaskBuilder<U> {
    pub fn new() -> Self {
        Self(Task {
            _type: TaskType::Compute,
            reads: Default::default(),
            writes: Default::default(),
            attachment_writes: vec![],
            callback: None
        })
    }
    pub fn read(mut self, r: impl Into<VirtualResource>) -> Self {
        self.0.reads.push(r.into());
        self
    }
    pub fn write(mut self, r: impl Into<VirtualResource>) -> Self {
        self.0.writes.push(r.into());
        self
    }
    pub fn set_function(mut self, task: impl FnOnce(&crate::context::GraphicsContext, &mut crate::per_frame_data::PerFrameData, &VirtualizedResources, &U) + 'static) -> Self {
        self.0.callback = Some(Box::new(task));
        self
    }
    pub fn dispatch(self) -> Task<U> {
        self.0
    }
}


pub struct PresentTaskBuilder;
impl PresentTaskBuilder {
    pub fn present<U>(swapchain: VirtualImage) -> Task<U> {
        Task::<U> {
            _type: TaskType::Present,
            reads: Default::default(),
            writes: vec![swapchain.into()],
            attachment_writes: vec![(swapchain.into(), vk::ImageLayout::PRESENT_SRC_KHR)],
            callback: None
        }
    }
}


pub struct GraphicsTaskBuilder<U>(Task<U>);
impl<U> GraphicsTaskBuilder<U> {
    pub fn new() -> Self {
        Self(Task {
            _type: TaskType::Graphics,
            reads: Default::default(),
            writes: Default::default(),
            attachment_writes: vec![],
            callback: None
        })
    }
    pub fn shader_read(mut self, r: impl Into<VirtualResource>) -> Self {
        self.0.reads.push(r.into());
        self
    }
    pub fn shader_write(mut self, r: impl Into<VirtualResource>) -> Self {
        self.0.writes.push(r.into());
        self
    }
    pub fn attachment_read(mut self, r: VirtualImage) -> Self {
        self.0.reads.push(r.into());
        self
    }
    pub fn attachment_write(mut self, r: VirtualImage, target: vk::ImageLayout) -> Self {
        self.0.writes.push(r.into());
        self.0.attachment_writes.push((r.into(), target));
        self
    }
    pub fn set_function(mut self, task: impl FnOnce(&crate::context::GraphicsContext, &mut crate::per_frame_data::PerFrameData, &VirtualizedResources, &U) + 'static) -> Self {
        self.0.callback = Some(Box::new(task));
        self
    }
    pub fn dispatch(self) -> Task<U> {
        self.0
    }
}

pub struct TransferTaskBuilder;
impl TransferTaskBuilder {
    pub(crate) fn clear_buffer<U>(buffer: VirtualBuffer) -> Task<U> {
        Task {
            _type: TaskType::Transfer,
            reads: vec![],
            writes: vec![buffer.into()],
            attachment_writes: vec![],
            callback: Some(Box::new(move |ctx, fif, resources, _| unsafe {
                let buffer = resources.get_buffer(buffer);

                ctx.device.cmd_fill_buffer(fif.cmd, buffer, 0, vk::WHOLE_SIZE, 0);
            })),
        }
    }

    pub(crate) fn write_buffer<U>(buffer: VirtualBuffer, data: Vec<u8>) -> Task<U> {
        Task {
            _type: TaskType::Transfer,
            reads: vec![],
            writes: vec![buffer.into()],
            attachment_writes: vec![],
            callback: Some(Box::new(move |ctx, fif, resources, _| unsafe {
                let buffer = resources.get_buffer(buffer);

                ctx.device.cmd_update_buffer(fif.cmd, buffer, 0, &data);
            })),
        }
    }

    pub(crate) fn clear_image<U>(image: VirtualImage) -> Task<U> {
        Task {
            _type: TaskType::Transfer,
            reads: vec![],
            writes: vec![image.into()],
            attachment_writes: vec![(image.into(), vk::ImageLayout::TRANSFER_DST_OPTIMAL)],
            callback: Some(Box::new(move |ctx, fif, resources, _| unsafe {
                let (image, image_view) = resources.get_image(image);

                let ranges = [
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .base_array_layer(0)
                        .base_mip_level(0)
                        .level_count(vk::REMAINING_MIP_LEVELS)
                        .layer_count(vk::REMAINING_ARRAY_LAYERS)
                ];

                ctx.device.cmd_clear_color_image(fif.cmd, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue::default(), &ranges);
            })),
        }
    }

    pub(crate) fn copy_buffer_to_buffer<U>(src: VirtualBuffer, dst: VirtualBuffer, src_offset: u64, dst_offset: u64, size: u64) -> Task<U> {
        Task {
            _type: TaskType::Transfer,
            reads: vec![src.into()],
            writes: vec![dst.into()],
            attachment_writes: vec![],
            callback: Some(Box::new(move |ctx, fif, resources, _| unsafe {
                let src = resources.get_buffer(src);
                let dst = resources.get_buffer(dst);
                
                let regions = [vk::BufferCopy2::default().dst_offset(dst_offset).src_offset(src_offset).size(size)];

                let info = vk::CopyBufferInfo2::default()
                    .dst_buffer(dst)
                    .src_buffer(src)
                    .regions(&regions);

                ctx.device.cmd_copy_buffer2(fif.cmd, &info);
            })),
        }
    }
}

pub struct TaskGraph<U> {
    graph: Graph<Task<U>, TaskToTaskEdge>,
    root: NodeIndex,
}

impl<U> Default for TaskGraph<U> {
    fn default() -> Self {
        let mut graph = Graph::<Task<U>, TaskToTaskEdge>::new();

        let root = graph.add_node(Task { _type: TaskType::Root, ..Default::default() });

        Self { graph, root }
    }
}

impl<U> TaskGraph<U> {    
    pub fn add(&mut self, t: Task<U>) {
        // reasources that are either read or written to by this task
        let new_reads: HashSet<VirtualResource> = HashSet::from_iter(t.reads.iter().cloned());
        let new_writes: HashSet<VirtualResource> = HashSet::from_iter(t.writes.iter().cloned());

        let mut prev_tasks_to_draw_dependencies_from = Vec::<(NodeIndex, TaskToTaskEdge)>::new();
        

        // fetch other tasks that possibly read or write to these resources
        for task_index in self.graph.node_indices() {
            let task = self.graph.node_weight(task_index).unwrap();

            let old_reads: HashSet<VirtualResource> = HashSet::from_iter(task.reads.iter().cloned());
            let old_writes: HashSet<VirtualResource> = HashSet::from_iter(task.writes.iter().cloned());

            // read -> read hazard (do nothing)

            // read -> write hazard
            let new_writes_old_reads = old_reads.intersection(&new_writes);
            for res in new_writes_old_reads {
                prev_tasks_to_draw_dependencies_from.push((
                    task_index, TaskToTaskEdge {
                        resource: *res,
                        from: Access::Read,
                        to: Access::Write,
                    }
                ));
            }
            
            // write -> read hazard
            let new_reads_old_writes = old_writes.intersection(&new_reads);
            for res in new_reads_old_writes {
                prev_tasks_to_draw_dependencies_from.push((
                    task_index, TaskToTaskEdge {
                        resource: *res,
                        from: Access::Write,
                        to: Access::Read,
                    }
                ));
            }
            
            // write -> write hazard
            let new_writes_old_writes = old_writes.intersection(&new_writes);
            for res in new_writes_old_writes {
                prev_tasks_to_draw_dependencies_from.push((
                    task_index, TaskToTaskEdge {
                        resource: *res,
                        from: Access::Write,
                        to: Access::Write,
                    }
                ));
            }
        }

        let new_node_index = self.graph.add_node(t);
        for (node_index, edge) in prev_tasks_to_draw_dependencies_from {
            self.graph.add_edge(node_index, new_node_index, edge);
        }

        for resource in new_reads {
            self.graph.add_edge(self.root, new_node_index, TaskToTaskEdge {
                resource,
                from: Access::None,
                to: Access::Read,
            });
        }


        for resource in new_writes {
            self.graph.add_edge(self.root, new_node_index, TaskToTaskEdge {
                resource,
                from: Access::None,
                to: Access::Write,
            });
        }
    }

    // TODO: this implementation FORCES parallel edges or pipelines in the graph to be executed in lock-step, even though they can be executed completely separately (on separate queues even!)
    pub fn compile(self) -> CompiledTaskGraph<U> {
        // when false, forces every task to be serialized sequentially even if they do not depend on each other
        let incremental_barrier_build = false;

        let topo_sorted_tasks = petgraph::algo::toposort(&self.graph, None).unwrap();
              
        let mut current_pass_index = 0;
        let mut current_resource_states = HashMap::<VirtualResource, ResourceState>::new();
        let mut accumulated_barriers_for_current_pass = HashMap::<VirtualResource, Barrier>::new();
        let mut node_to_pass_index_mapping = HashMap::<NodeIndex, usize>::new();
        let mut passes = vec![Pass::Task { nodes: vec![] }];

        // initialize first time we access resources with the default NONE access flags and stage flags 
        for edge in self.graph.edge_weights() {
            current_resource_states.entry(edge.resource).or_insert(ResourceState {
                stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                access_mask: vk::AccessFlags2::MEMORY_WRITE,
                image_layout: match &edge.resource {
                    VirtualResource::Buffer(_) => None,
                    VirtualResource::Image(_) => Some(vk::ImageLayout::UNDEFINED),
                }
            });
        }

        assert_eq!(topo_sorted_tasks[0], self.root);

        for new_task in topo_sorted_tasks {
            let task = self.graph.node_weight(new_task).unwrap();

            // check previously defined tasks in the current pass
            // if there is ANY edge connecting these resources, then they are dependent on each other
            if let Pass::Task { nodes } = &passes[current_pass_index] {
                let mut must_flush_new_pass = false;
                
                let mut all_previous_nodes_brah = Vec::<NodeIndex>::new();
                for pass in &passes {
                    if let Pass::Task { nodes: n1 } = pass {
                        all_previous_nodes_brah.extend_from_slice(&n1);
                    }
                }
                
                for prev_task in all_previous_nodes_brah.iter() {
                    if self.graph.contains_edge(*prev_task, new_task) {
                        // don't create the new pass immediately, keep accumulating barriers
                        for edge_ref in self.graph.edges_connecting(*prev_task, new_task) {
                            let edge = edge_ref.weight();
                            let new_task = self.graph.node_weight(new_task).unwrap();
                            let resource = edge.resource;

                            // check current state of resource in resource state
                            let current_resource_state = current_resource_states[&resource];

                            // check how this resource is used in the next task? (i.e target pipeline stage)
                            let new_task_pipeline_stage = match new_task._type {
                                TaskType::Root => unreachable!(),
                                TaskType::Compute => vk::PipelineStageFlags2::COMPUTE_SHADER,
                                TaskType::Transfer => vk::PipelineStageFlags2::ALL_TRANSFER,
                                TaskType::Graphics => vk::PipelineStageFlags2::ALL_GRAPHICS,
                                TaskType::Present => vk::PipelineStageFlags2::NONE,
                            };

                            // if the resource has an associated image layout, fetch it
                            let old_layout = current_resource_state.image_layout;
                            let new_layout = new_task.attachment_writes.iter().find(|(r, _)| *r == resource).map(|(_, x)| *x);

                            // otherwise, if we NEED a layout (i.e image resource), simply default to GENERAL LAYOUT
                            let new_layout = new_layout.or_else(|| match resource {
                                VirtualResource::Buffer(virtual_buffer) => None,
                                VirtualResource::Image(virtual_image) => Some(vk::ImageLayout::GENERAL),
                            });

                            // create barrier from the current state of resource to HOW the resource is being used in the new state
                            let to_access = edge.to;

                            // write and read accesses will be different for each stage type
                            let write_only_access = match new_task._type {
                                TaskType::Root => unreachable!(),
                                TaskType::Compute => vk::AccessFlags2::SHADER_WRITE,
                                TaskType::Transfer => vk::AccessFlags2::TRANSFER_WRITE,
                                TaskType::Graphics => match new_layout {
                                    Some(vk::ImageLayout::GENERAL) => vk::AccessFlags2::SHADER_WRITE,
                                    Some(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL) => vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                                    Some(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL) => vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,                                    
                                    None => vk::AccessFlags2::SHADER_WRITE,
                                    _ => unimplemented!()
                                },
                                TaskType::Present => vk::AccessFlags2::NONE
                            };
                            
                            let read_access = match new_task._type {
                                TaskType::Root => unreachable!(),
                                TaskType::Compute => vk::AccessFlags2::SHADER_READ,
                                TaskType::Transfer => vk::AccessFlags2::TRANSFER_READ,
                                TaskType::Graphics => match new_layout {
                                    Some(vk::ImageLayout::GENERAL) => vk::AccessFlags2::SHADER_READ,
                                    Some(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL) => vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                                    Some(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL) => vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,                                    
                                    None => vk::AccessFlags2::SHADER_READ,
                                    _ => unimplemented!()
                                },
                                TaskType::Present => vk::AccessFlags2::NONE
                            };
                            
                            // FIXME: this is EXTREMELY conservative. must fix!
                            let to_state = ResourceState {
                                stage_mask: new_task_pipeline_stage,
                                image_layout: new_layout,
                                access_mask: match to_access {
                                    Access::Write => write_only_access | read_access,
                                    Access::Read => read_access,
                                    _ => unreachable!(),
                                },
                            };

                            let is_hazard = to_state.access_mask != current_resource_state.access_mask || (current_resource_state.access_mask & write_only_access) != vk::AccessFlags2::empty();

                            if is_hazard {
                                let new_barrier = Barrier {
                                    src_stage_mask: current_resource_state.stage_mask,
                                    dst_stage_mask: to_state.stage_mask,
                                    src_access_mask: current_resource_state.access_mask,
                                    dst_access_mask: to_state.access_mask,
                                    src_image_layout: old_layout,
                                    dst_image_layout: new_layout,
                                };
    
                                
                                // if there is no prior barrier sync point that we can write to, we must flush this task to a new pass
                                // we can only do this if we KNOW already that the prev-task was in a previous pass
                                // TODO: rewrite this. we should NOT be updating barriers in this part of the code. wtf do we do with resource state tracking???
                                if (passes.len() >= 2 && node_to_pass_index_mapping.get(prev_task).map(|x| *x < current_pass_index).unwrap_or(false)) && incremental_barrier_build {
                                    // just write the new barriers to the existing sync point
                                    if let Pass::Barrier { barriers } = &mut passes[current_pass_index-1] {
                                        barriers.insert(resource, new_barrier);

                                    } else {
                                        panic!();
                                    }


                                } else {
                                    // accumulate new barriers, since will flush them to create the new pass
                                    accumulated_barriers_for_current_pass.entry(resource).or_insert(new_barrier).accumulate(new_barrier);
                                    must_flush_new_pass = true;
                                }
                                
                            }
                        }                 
                    }
                }

                if must_flush_new_pass {


                    // 1: flush any barriers that we have accumulated so far
                    let barriers = accumulated_barriers_for_current_pass.drain().collect::<HashMap::<VirtualResource, Barrier>>();

                    // 2: create Pass::Barrier pass and add barriers, update resource states to their destination flags and such
                    for (resource, barrier) in barriers.iter() {
                        let state = current_resource_states.get_mut(resource).unwrap();
                        state.access_mask = barrier.dst_access_mask;
                        state.stage_mask = barrier.dst_stage_mask;   

                        if let Some(dst_image_layout) = barrier.dst_image_layout {
                            state.image_layout = barrier.dst_image_layout;
                        }
                    }
                    
                    // 3: swap to new Pass::Task with the new node       
                    let barrier_pass = Pass::Barrier { barriers };
                    let single_task_pass = Pass::Task { nodes: vec![new_task] }; 
                    
                    passes.push(barrier_pass);
                    passes.push(single_task_pass);
                    current_pass_index += 2;
                    node_to_pass_index_mapping.insert(new_task, current_pass_index);                    
                } else {
                    if let Pass::Task { nodes } = &mut passes[current_pass_index] {
                        nodes.push(new_task);
                        node_to_pass_index_mapping.insert(new_task, current_pass_index);
                    }
                }
            }
        }

        // dbg!(&passes);

        CompiledTaskGraph {
            graph: self,
            passes,
        }
    }
}

  
#[derive(Debug)]
enum Pass {
    Task {
        nodes: Vec<NodeIndex>
    },
    Barrier {
        barriers: HashMap::<VirtualResource, Barrier>,
    },
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
struct Barrier {
    src_image_layout: Option<vk::ImageLayout>,
    dst_image_layout: Option<vk::ImageLayout>,
    
    src_stage_mask: lye::vk::PipelineStageFlags2,
    dst_stage_mask: lye::vk::PipelineStageFlags2,
    src_access_mask: lye::vk::AccessFlags2,
    dst_access_mask: lye::vk::AccessFlags2,
}

impl Barrier {
    fn accumulate(&mut self, new: Barrier) {
        self.src_stage_mask |= new.src_stage_mask;
        self.src_access_mask |= new.src_access_mask;
        self.dst_access_mask |= new.dst_access_mask;
        self.dst_stage_mask |= new.dst_stage_mask;
    }
}

#[derive(Clone, Copy)]
struct ResourceState {
    stage_mask: lye::vk::PipelineStageFlags2,
    access_mask: lye::vk::AccessFlags2,
    image_layout: Option<lye::vk::ImageLayout>,
}

#[derive(Clone, Copy)]
pub struct PhysicalImage {
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub subresource_range: vk::ImageSubresourceRange
}

pub struct CompiledTaskGraph<U> {
    graph: TaskGraph<U>,
    passes: Vec<Pass>,
}
impl<U> CompiledTaskGraph<U> {
    pub(crate) unsafe fn execute(
        mut self,
        buffers: HashMap<VirtualBuffer, lye::vk::Buffer>,
        images: HashMap<VirtualImage, PhysicalImage>,
        ctx: &crate::context::InnerGraphicsContext,
        fif: &mut crate::per_frame_data::PerFrameData,
        user_data: &U,
    ) {
        let resources = VirtualizedResources {
            buffers: buffers.clone(),
            images: images.clone()
        };

        for pass in self.passes {
            match pass {
                Pass::Task { nodes } => {
                    for node_index in nodes {
                        let node = self.graph.graph.node_weight_mut(node_index).unwrap();
                    
                        if let Some(callback) = node.callback.take() {
                            callback(ctx, fif, &resources, user_data);
                        }
                    }
                },
                Pass::Barrier { barriers } => {
                    let mut image_barriers = Vec::<lye::vk::ImageMemoryBarrier2<'static>>::new();
                    let mut buffer_barriers = Vec::<lye::vk::BufferMemoryBarrier2<'static>>::new();

                    for (virtual_resource, barrier) in barriers {
                        match virtual_resource {
                            VirtualResource::Buffer(virtual_buffer) => {
                                let vk_buffer = buffers[&virtual_buffer];
                            
                                let buffer_barrier = lye::vk::BufferMemoryBarrier2::<'static>::default()
                                    .buffer(vk_buffer)
                                    .src_stage_mask(barrier.src_stage_mask)
                                    .dst_stage_mask(barrier.dst_stage_mask)
                                    .src_access_mask(barrier.src_access_mask)
                                    .dst_access_mask(barrier.dst_access_mask)
                                    .offset(0)
                                    .size(lye::vk::WHOLE_SIZE)
                                    .src_queue_family_index(0)
                                    .dst_queue_family_index(0);
                                buffer_barriers.push(buffer_barrier);
                            },
                            VirtualResource::Image(virtual_image) => {
                                let PhysicalImage { image, subresource_range, .. } = images[&virtual_image];

                                let old_layout = barrier.src_image_layout.unwrap();
                                let new_layout = barrier.dst_image_layout.unwrap();
                                

                                let image_barrier = vk::ImageMemoryBarrier2::default()
                                    .old_layout(old_layout)
                                    .new_layout(new_layout)
                                    .src_stage_mask(barrier.src_stage_mask)
                                    .dst_stage_mask(barrier.dst_stage_mask)
                                    .src_access_mask(barrier.src_access_mask)
                                    .dst_access_mask(barrier.dst_access_mask)
                                    .src_queue_family_index(0)
                                    .dst_queue_family_index(0)
                                    .image(image)
                                    .subresource_range(subresource_range); 
                                image_barriers.push(image_barrier);
                            },
                        }
                    }

                    let dependency_info = vk::DependencyInfo::default()
                        .buffer_memory_barriers(&buffer_barriers)
                        .image_memory_barriers(&image_barriers);

                    ctx.device.cmd_pipeline_barrier2(fif.cmd, &dependency_info);
                },
            }
        }
    }
    
    pub(crate) fn debug(&self) {
        for pass in self.passes.iter() {
            dbg!(pass);
        }
    }
}

#[cfg(test)]
mod task_graph_tests {

    type ComputeTaskBuilder = super::ComputeTaskBuilder::<()>;
    type TaskGraph = super::TaskGraph::<()>;
    use super::{VirtualBuffer, VirtualImage};

    #[test]
    fn completely_parallel() {
        let a = VirtualBuffer("a");
        let b = VirtualBuffer("b");
        let c = VirtualBuffer("c");
        let d = VirtualBuffer("d"); 

        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .write(a)
            .dispatch()
        );

        task_graph.add(ComputeTaskBuilder::new()
            .write(b)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .write(c)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .write(d)
            .dispatch()
        );  

        task_graph.compile();
    }   


    #[test]
    fn edge_case() {
        let buffer = VirtualBuffer("buffer");
        let buffer2 = VirtualBuffer("buffer2");

        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .write(buffer2)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .read(buffer2)
            .dispatch()
        );  

        task_graph.compile();
    }   


    #[test]
    fn pipeline() {
        let buffer = VirtualBuffer("buffer");

        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .write(buffer)
            .dispatch() 
        );

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .write(buffer)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .write(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   


    #[test]
    fn write_after_write() {
        let buffer = VirtualBuffer("buffer");


        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   


    #[test]
    fn simple_read() {
        let buffer = VirtualBuffer("buffer");


        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   

    #[test]
    fn simple_write() {
        let buffer = VirtualBuffer("buffer");


        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   

    #[test]
    fn simple_write_read() {
        let buffer = VirtualBuffer("buffer");


        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   

    #[test]
    fn simple_read_write() {
        let buffer = VirtualBuffer("buffer");


        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   


    #[test]
    fn parallel_read() {
        let buffer = VirtualBuffer("buffer");

        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }   


    #[test]
    fn test_task_graph() {
        let buffer = VirtualBuffer("buffer");

        let mut task_graph = TaskGraph::default();
        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );

        task_graph.add(ComputeTaskBuilder::new()
            .write(buffer)
            .dispatch()
        );  

        task_graph.add(ComputeTaskBuilder::new()
            .read(buffer)
            .dispatch()
        );  

        task_graph.compile();
    }


}
