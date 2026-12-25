use std::collections::{HashMap, HashSet, VecDeque};
use crate::bipartite::*;

#[derive(Debug)]
struct Resource(TemporalVirtualResource);
struct Task {
    reads: Vec<VirtualResource>,
    writes: Vec<VirtualResource>,
}

struct ResourceToTask;
struct TaskToResource;


pub struct ComputeTaskBuilder(ComputeTask);
pub struct ComputeTask {
    reads: Vec<VirtualResource>,
    writes: Vec<VirtualResource>,
}

impl ComputeTaskBuilder {
    fn new() -> Self {
        Self(ComputeTask {
            reads: Default::default(),
            writes: Default::default(),
        })
    }
    fn read(mut self, r: VirtualResource) -> Self {
        self.0.reads.push(r);
        self
    }
    fn read_write(mut self, r: VirtualResource) -> Self {
        self.0.writes.push(r);
        self
    }
    fn dispatch(self) -> ComputeTask {
        self.0
    }
}

#[derive(Default)]
pub(crate) struct TaskGraph {
    virtual_resource_lookup: HashMap<VirtualResource, TemporalVirtualResource>,
    temporal_virtual_resource_lookup: HashMap<TemporalVirtualResource, BipartiteNodeIndexA<Resource>>,
    graph: crate::bipartite::BipartiteGraph<Resource, Task, ResourceToTask, TaskToResource>,
}

impl TaskGraph {
    fn get_or_set_resource_read(&mut self, r: VirtualResource) -> BipartiteNodeIndexA<Resource> {
        if let Some(temporal_virtual_resource) = self.virtual_resource_lookup.get(&r) {
            self.temporal_virtual_resource_lookup[temporal_virtual_resource]
        } else {
            let temporal_resource = TemporalVirtualResource(r.0, 0);
            let node_index = self.graph.add_node_a(Resource(temporal_resource));
            self.temporal_virtual_resource_lookup.insert(temporal_resource, node_index);
            self.virtual_resource_lookup.insert(r, temporal_resource);
            node_index
        }
    }

    fn set_new_resource_write(&mut self, r: VirtualResource) -> BipartiteNodeIndexA<Resource> {
        let new_temporality = if let Some(x) = self.virtual_resource_lookup.get(&r) {
            x.1 + 1
        } else { 0 };

        let temporal_resource = TemporalVirtualResource(r.0, new_temporality);
        
        let node_index = self.graph.add_node_a(Resource(temporal_resource));
        self.temporal_virtual_resource_lookup.insert(temporal_resource, node_index);
        *self.virtual_resource_lookup.get_mut(&r).unwrap() = temporal_resource;
        node_index
    }
    
    pub fn add(&mut self, t: ComputeTask) {
        let task_node = self.graph.add_node_b(Task {
            reads: t.reads.clone(),
            writes: t.writes.clone()
        });

        for read_resource in t.reads {
            let resource_node = self.get_or_set_resource_read(read_resource);
            self.graph.update_edge_a_to_b(resource_node, task_node, ResourceToTask);
        }

        for write_resource in t.writes {
            let old_resource_node = self.get_or_set_resource_read(write_resource);
            let new_resource_node = self.set_new_resource_write(write_resource);
            
            self.graph.update_edge_a_to_b(old_resource_node, task_node, ResourceToTask);
            self.graph.update_edge_b_to_a(task_node, new_resource_node, TaskToResource);
        }
    }

    // 1. disconnected graphs (components) can be executed in parallel or in separate queues, they have no dependent "parts" that interact with each other
    // 2. every resource starts at None access
    // 3. barriers are put between tasks
    // for now, assume all tasks are pipeline dependent, and that there will not be disconnected components (for now)
    // fow now, assume that parallel tasks (those that read from the same resource and write to unique resources), are executed sequentially. the GPU should run these concurrently anyways because there isn't a barrier between them
    fn compile(self, given_resources: Vec<VirtualResource>) {

        let mut states = HashMap::<VirtualResource, Access>::new();
        let mut pass = CurrentPass::Resources;

        struct TraversalNode {
            node_index: Either<BipartiteNodeIndexA<Resource>, BipartiteNodeIndexB<Task>>,
        }

        #[derive(PartialEq, Eq, Debug)]
        enum CurrentPass {
            Tasks,
            Resources,
        }

        let mut queue = VecDeque::<TraversalNode>::from_iter(given_resources.into_iter().map(|vr| {
            let temporal_virtual_resource = TemporalVirtualResource(vr.0, 0); // state at t=0
            let bipartite_node_index_a = *self.temporal_virtual_resource_lookup.get(&temporal_virtual_resource).unwrap();

            TraversalNode {
                node_index: Either::A(bipartite_node_index_a),
            }
        }));

        enum PassData {
            Resources {
                barriers: Vec<Barrier>
            },
            Tasks,
        }
        
        let mut passes = Vec::<PassData>::new();
        let mut tmp_flush_resource_states = Vec::<Barrier>::new();

        while let Some(traversal_node) = queue.pop_back() {
            match traversal_node.node_index {
                Either::A(_) => if pass == CurrentPass::Tasks {
                    // flush tasks
                    dbg!("flush tasks");


                    pass = CurrentPass::Resources;
                },
                Either::B(_) => if pass == CurrentPass::Resources {
                    // flush resources
                    dbg!("flush resources");

                    for Barrier { resource, from, to } in tmp_flush_resource_states.drain(..) {
                        // BARRIER!!!!
                        println!("resource must have barrier: {from:?} -> {to:?}");
                        *states.get_mut(&resource).unwrap() = to;
                    }
                    

                    pass = CurrentPass::Tasks;
                },
            }

            match traversal_node.node_index {
                Either::A(index_a) => {
                    assert_eq!(pass, CurrentPass::Resources);
                    let resource = self.graph.get_node_a(index_a);
                    let temporal_virtual_resource = &resource.0;
                    let virtual_resource = VirtualResource(temporal_virtual_resource.0);
                    
                    let entry = states.entry(virtual_resource);
                    let access = entry.or_insert(Access::None);
                    dbg!(resource);
                
                    let previous_access = access.clone();
                    let mut new_access = Access::Read;

                    let outgoing_edges = self.graph.edges_directed_outgoing_node_a(index_a);
                
                    for edge in outgoing_edges {
                        dbg!("OUTGOING TOWARDS TASK NODE");
                        queue.push_back(TraversalNode {
                            node_index: Either::B(edge.target),
                        });

                        // what the fuck?
                        let written_to_resources_by_next_task_node = self.graph.edges_directed_outgoing_node_b(edge.target).map(|task_to_resource_edge| task_to_resource_edge.target).collect::<Vec<_>>();
                        
                        // if the current resource is "written to", then the new acces MUST become Access::ReadWrite instead
                        if written_to_resources_by_next_task_node.iter().map(|next_resource_node| self.graph.get_node_a(*next_resource_node).0).map(|temporal_virtual_resource| VirtualResource(temporal_virtual_resource.0)).any(|x| x == virtual_resource) {
                            new_access = Access::ReadWrite;
                        }
                    }

                    tmp_flush_resource_states.push(Barrier {
                        resource: virtual_resource,
                        from: previous_access,
                        to: new_access,
                    });
                },
                Either::B(index_b) => {
                    assert_eq!(pass, CurrentPass::Tasks);
                    let task = self.graph.get_node_b(index_b);
                    dbg!("TASK!!");
                    
                    let outgoing_edges = self.graph.edges_directed_outgoing_node_b(index_b);
                
                    for edge in outgoing_edges {
                        queue.push_back(TraversalNode {
                            node_index: Either::A(edge.target),
                        });

                        /*
                        let resource = self.graph.get_node_a(edge.target);
                        let temporal_virtual_resource = &resource.0;
                        let virtual_resource = VirtualResource(temporal_virtual_resource.0);

                        let entry = states.entry(virtual_resource);
                        let access = entry.or_insert(Access::Write);

                        tmp_flush_resource_states.push(Barrier {
                            resource: virtual_resource,
                            from: previous_access,
                            to: new_access,
                        });
                        */
                    }
                },
            }
        }

        // start at the root resource nodes
        // find the next tasks that consume the resource nodes
        // visit those task nodes
        // look at the nodes that are outputted by these task nodes
        // repeat????
        // ????
        // profit
    }
}



#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Access {
    None,
    Everything,
    Write,
    Read,
    ReadWrite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Barrier {
    resource: VirtualResource,
    from: Access,
    to: Access,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Command {
    Barrier {
        resource: VirtualResource,
        from: Access,
        to: Access,
    },
    Dispatch {
        task_index: usize,
    },
}


#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
struct VirtualResource(&'static str);

#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
struct TemporalVirtualResource(&'static str, u32);



#[test]
fn test_task_graph() {
    let buffer = VirtualResource("buffer");
    
    let mut task_graph = TaskGraph::default();
    task_graph.add(ComputeTaskBuilder::new()
        .read(buffer)
        .dispatch()
    );
    
    task_graph.add(ComputeTaskBuilder::new()
        .read_write(buffer)
        .dispatch()
    );


    task_graph.add(ComputeTaskBuilder::new()
        .read(buffer)
        .dispatch()
    );

    task_graph.compile(vec![buffer]);
}
