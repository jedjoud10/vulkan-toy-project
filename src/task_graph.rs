use std::collections::{HashMap, HashSet, VecDeque};
use lye::vk;
use petgraph::{Graph, graph::NodeIndex, visit::EdgeRef};

pub struct Task {
    reads: Vec<VirtualResource>,
    writes: Vec<VirtualResource>,
    callback: Option<Box<dyn FnOnce()>>,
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

pub type ComputeTaskFunction = Box<dyn FnOnce()>;

pub struct ComputeTaskBuilder(Task);
impl ComputeTaskBuilder {
    pub fn new() -> Self {
        Self(Task {
            reads: Default::default(),
            writes: Default::default(),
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
    pub fn set_function(mut self, task: ComputeTaskFunction) -> Self {
        self
    }
    pub fn dispatch(self) -> Task {
        self.0
    }
}


pub struct TransferTaskBuilder(Task);
impl TransferTaskBuilder {
    pub(crate) fn clear_buffer(buffer: VirtualBuffer) -> Task {
        todo!()
    }

    pub(crate) fn write_buffer(buffer: VirtualBuffer, data: &[u8]) -> Task {
        todo!()
    }
}

pub struct TaskGraph {
    graph: Graph<Task, TaskToTaskEdge>,
    root: NodeIndex,
}

impl Default for TaskGraph {
    fn default() -> Self {
        let mut graph = Graph::<Task, TaskToTaskEdge>::new();
        let root = graph.add_node(Task { reads: vec![], writes: vec![], callback: None });

        Self { graph, root }
    }
}

impl TaskGraph {    
    pub fn add(&mut self, t: Task) {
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
    pub fn compile<'a>(&'a self) -> CompiledTaskGraph<'a> {
        // let mut nodes = VecDeque::<petgraph::graph::NodeIndex>::new();
        // let mut marked = HashSet::<petgraph::graph::NodeIndex>::new();
        let topo_sorted_tasks = petgraph::algo::toposort(&self.graph, None).unwrap();
              
        let mut current_pass_index = 0;
        let mut current_resource_states = HashMap::<VirtualResource, ResourceState>::new();
        let mut accumulated_barriers_for_current_pass = HashMap::<VirtualResource, Barrier>::new();
        let mut passes = vec![Pass::Task { nodes: vec![] }];

        // initialize first time we access resources with the default NONE access flags and stage flags 
        for edge in self.graph.edge_weights() {
            current_resource_states.entry(edge.resource).or_insert(ResourceState {
                stage_mask: vk::PipelineStageFlags2::NONE,
                access_mask: vk::AccessFlags2::NONE
            });
        }

        assert_eq!(topo_sorted_tasks[0], self.root);

        for new_task in topo_sorted_tasks {
            dbg!(new_task);
            let task = self.graph.node_weight(new_task).unwrap();

            // check previously defined tasks in the current pass
            // if there is ANY edge connecting these resources, then they are dependent on each other
            if let Pass::Task { nodes } = &mut passes[current_pass_index] {
                let mut must_flush_new_pass = false;
                for prev_task in nodes.iter() {
                    if self.graph.contains_edge(*prev_task, new_task) {
                        // dependent tasks, must split into new pass
                        must_flush_new_pass = true;
                        
                        // don't create the new pass immediately, keep accumulating barriers
                        for edge_ref in self.graph.edges_connecting(*prev_task, new_task) {
                            let edge = edge_ref.weight();
                            let resource = edge.resource;

                            // check current state of resource in resource state
                            let current_resource_state = current_resource_states[&resource];

                            // create barrier from the current state of resource to HOW the resource is being used in the new state
                            let to_access = edge.to;

                            // FIXME: this is EXTREMELY conservative. must fix!
                            let to_state = ResourceState {
                                stage_mask: vk::PipelineStageFlags2::ALL_COMMANDS,
                                access_mask: match to_access {
                                    Access::Write => vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                                    Access::Read => vk::AccessFlags2::MEMORY_READ,
                                    _ => unreachable!(),
                                },
                            };

                            let new_barrier = Barrier {
                                src_stage_mask: current_resource_state.stage_mask,
                                dst_stage_mask: to_state.stage_mask,
                                src_access_mask: current_resource_state.access_mask,
                                dst_access_mask: to_state.access_mask
                            };

                            accumulated_barriers_for_current_pass.entry(resource).or_insert(new_barrier).accumulate(new_barrier);
                        }                 
                    }
                }

                if must_flush_new_pass {
                    dbg!("flushing");
                    // 1: flush any barriers that we have accumulated so far
                    let barriers = accumulated_barriers_for_current_pass.drain().collect::<HashMap::<VirtualResource, Barrier>>();

                    // 2: create Pass::Barrier pass and add barriers, update resource states to their destination flags and such
                    for (resource, barrier) in barriers.iter() {
                        let state = current_resource_states.get_mut(resource).unwrap();
                        state.access_mask = barrier.dst_access_mask;
                        state.stage_mask = barrier.dst_stage_mask;                        
                    }
                    
                    // 3: swap to new Pass::Task with the new node       
                    let barrier_pass = Pass::Barrier { barriers };
                    let single_task_pass = Pass::Task { nodes: vec![new_task] }; 
                    
                    passes.push(barrier_pass);
                    passes.push(single_task_pass);
                    current_pass_index += 2;
                } else {
                    nodes.push(new_task);
                }
            }
        }

        dbg!(passes);

        todo!()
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
}

pub struct CompiledTaskGraph<'a> {
    graph: &'a TaskGraph,
    passes: Vec<Pass>,
}
impl<'a> CompiledTaskGraph<'a> {
    pub fn instantiate(self, buffers: HashMap<VirtualBuffer, lye::vk::Buffer>, image: HashMap<VirtualImage, lye::vk::Image>) -> TaskCommands {
        let commands = self.passes.into_iter().map(|pass| {

            match pass {
                Pass::Task { nodes } => todo!(),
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

                            },
                        }
                    }

                    Command::Barriers { image_barriers, buffer_barriers }
                },
            }
        });

        TaskCommands(commands.collect::<Vec<Command>>())
    }
}

enum Command {
    Barriers {
        image_barriers: Vec<lye::vk::ImageMemoryBarrier2<'static>>,
        buffer_barriers: Vec<lye::vk::BufferMemoryBarrier2<'static>>,
    },
    Tasks {

    }
}

pub struct TaskCommands(Vec<Command>);
impl TaskCommands {
    pub(crate) fn execute(self, ctx: &crate::context::InnerGraphicsContext, cmd: lye::vk::CommandBuffer, scratch_buffer: &mut crate::buffer::ScratchBuffer) {
        todo!()
    }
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
