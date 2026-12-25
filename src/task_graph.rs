use std::collections::{HashMap, HashSet, VecDeque};
use petgraph::{Graph, visit::EdgeRef};

pub struct Task {
    reads: Vec<VirtualResource>,
    writes: Vec<VirtualResource>,
    callback: Box<dyn FnOnce()>,
}



#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Write,
    Read,
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub struct VirtualResource(&'static str);

#[derive(Debug)]
struct TaskToTaskEdge {
    pub resource: VirtualResource,
    pub from: Access,
    pub to: Access,
}

pub struct ComputeTaskBuilder(Task);
impl ComputeTaskBuilder {
    fn new() -> Self {
        Self(Task {
            reads: Default::default(),
            writes: Default::default(),
            callback: Box::new(|| {})
        })
    }
    fn read(mut self, r: VirtualResource) -> Self {
        self.0.reads.push(r);
        self
    }
    fn write(mut self, r: VirtualResource) -> Self {
        self.0.writes.push(r);
        self
    }
    fn dispatch(self) -> Task {
        self.0
    }
}

#[derive(Default)]
pub struct TaskGraph {
    graph: Graph<Task, TaskToTaskEdge>,
}

impl TaskGraph {    
    pub fn add(&mut self, t: Task) {
        // reasources that are either read or written to by this task
        let new_reads: HashSet<VirtualResource> = HashSet::from_iter(t.reads.iter().cloned());
        let new_writes: HashSet<VirtualResource> = HashSet::from_iter(t.writes.iter().cloned());

        let mut prev_tasks_to_draw_dependencies_from = Vec::<(petgraph::graph::NodeIndex, TaskToTaskEdge)>::new();
        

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
    }

    // TODO: this implementation FORCES parallel edges or pipelines in the graph to be executed in lock-step, even though they can be executed completely separately (on separate queues even!)
    pub fn compile(self) -> CompiledTaskGraph {
        // let mut nodes = VecDeque::<petgraph::graph::NodeIndex>::new();
        // let mut marked = HashSet::<petgraph::graph::NodeIndex>::new();
        
        // assume that graph has no cycles
        
        /*
        struct TraversalNode {
            node_index: petgraph::graph::NodeIndex,
            depth: u32,
        }

        let mut nodes = VecDeque::<TraversalNode>::new();
        let mut visited = HashSet::<petgraph::graph::NodeIndex>::new();
        
        #[derive(Debug)]
        struct Pass {
            depth: u32,
            // pre_task_resource_states: HashMap::<VirtualResource, Access>,
            nodes: Vec<petgraph::graph::NodeIndex>,
            // post_task_resource_states: HashMap::<VirtualResource, Access>,
        }

        let mut passes = HashMap::<u32, Pass>::new();

        for node_index in self.graph.node_indices() {
            if self.graph.edges_directed(node_index, petgraph::Incoming).count() == 0 {
                nodes.push_back(TraversalNode {
                    node_index,
                    depth: 0
                });
            }
        }
        
        while let Some(TraversalNode { node_index, depth }) = nodes.pop_front() {
            let pass = passes.entry(depth).or_insert_with(|| Pass {
                depth,
                nodes: Vec::new(),
                // pre_task_resource_states: HashMap::new(),
                // post_task_resource_states: HashMap::new()            
            });

            pass.nodes.push(node_index);
            
            let edges = self.graph.edges_directed(node_index, petgraph::Outgoing);
            for edge in edges {
                let TaskToTaskEdge { resource, from, to } = edge.weight();
                
                // pass.pre_task_resource_states.insert(*resource, *from);
                // pass.post_task_resource_states.insert(*resource, *to);
                
                /*
                let entry = resource_states.entry(*resource).or_insert(State::None);
                
                if *entry == State::None {
                    // barrier from UNDEFINED/NONE to TARGET
                    *entry = match to {
                        Access::Write => State::Write,
                        Access::Read => State::Read,
                    } 
                }
                */

                if visited.insert(edge.target()) {
                    nodes.push_back(TraversalNode { node_index: edge.target(), depth: depth + 1 });
                }
            }
        }


        dbg!(passes);
        */
        todo!()
    }
}

pub struct CompiledTaskGraph {}

#[test]
fn edge_case() {
    let buffer = VirtualResource("buffer");
    let buffer2 = VirtualResource("buffer2");
    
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
    let buffer = VirtualResource("buffer");
    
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
fn parallel_read() {
    let buffer = VirtualResource("buffer");
    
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
    let buffer = VirtualResource("buffer");
    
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
