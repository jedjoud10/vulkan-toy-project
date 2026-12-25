use std::marker::PhantomData;

use petgraph::visit::EdgeRef;


#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Either<A,B> {
    A(A), B(B)
}

impl<A,B> Either<A, B> {
    pub fn is_a(&self) -> bool {
        match self {
            Either::A(_) => true,
            Either::B(_) => false,
        }
    }

    pub fn is_b(&self) -> bool {
        match self {
            Either::A(_) => false,
            Either::B(_) => true,
        }
    }

    pub fn map_a(&self) -> Option<&A> {
        match &self {
            Either::A(a) => Some(a),
            Either::B(_) => None,
        }
    }

    pub fn map_b(&self) -> Option<&B> {
        match &self {
            Either::A(_) => None,
            Either::B(b) => Some(b),
        }
    }

    pub fn map<APrime, BPrime>(&self, map_a: impl FnOnce(&A) -> APrime, map_b: impl FnOnce(&B) -> BPrime) -> Either<APrime, BPrime> {
        match self {
            Either::A(a) => Either::A(map_a(a)),
            Either::B(b) => Either::B(map_b(b)),
        }
    }
}


#[derive(Clone, Debug)]
pub struct BipartiteGraph<A, B, EA2B, EB2A> {
    pub graph: petgraph::Graph<Either<A,B>, Either<EA2B, EB2A>>,
}

impl<A, B, EA2B, EB2A> Default for BipartiteGraph<A, B, EA2B, EB2A> {
    fn default() -> Self {
        Self { graph: Default::default() }
    }
}

#[derive(Debug, Hash)]
pub struct BipartiteNodeIndexA<T>(petgraph::graph::NodeIndex, PhantomData<T>);
impl<T> Clone for BipartiteNodeIndexA<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), self.1.clone())
    }
}
impl<T> Copy for BipartiteNodeIndexA<T> {}
impl<T> PartialEq for BipartiteNodeIndexA<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<T> Eq for BipartiteNodeIndexA<T> {
}

#[derive(Debug, Hash)]
pub struct BipartiteNodeIndexB<T>(petgraph::graph::NodeIndex, PhantomData<T>);
impl<T> Clone for BipartiteNodeIndexB<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone(), self.1.clone())
    }
}
impl<T> Copy for BipartiteNodeIndexB<T> {}
impl<T> PartialEq for BipartiteNodeIndexB<T> {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl<T> Eq for BipartiteNodeIndexB<T> {
}

fn new_a<T>(index: petgraph::graph::NodeIndex) -> BipartiteNodeIndexA<T> {
    BipartiteNodeIndexA(index, PhantomData::default())
}
fn new_b<T>(index: petgraph::graph::NodeIndex) -> BipartiteNodeIndexB<T> {
    BipartiteNodeIndexB(index, PhantomData::default())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BipartiteEdgeIndexAtoB<E>(petgraph::graph::EdgeIndex, PhantomData<E>);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BipartiteEdgeIndexBtoA<E>(petgraph::graph::EdgeIndex, PhantomData<E>);

pub struct BipartiteEdgeBtoAReference<'a, B, A, EB2A> {
    pub weight: &'a EB2A,
    pub source: BipartiteNodeIndexB<B>, 
    pub target: BipartiteNodeIndexA<A>,
}

pub struct BipartiteEdgeAtoBReference<'a, B, A, EA2B> {
    pub weight: &'a EA2B,
    pub source: BipartiteNodeIndexA<A>, 
    pub target: BipartiteNodeIndexB<B>,
}


impl<A,B,EA2B,EB2A> BipartiteGraph<A,B,EA2B,EB2A> {
    pub fn add_node_a(&mut self, value: A) -> BipartiteNodeIndexA<A> { 
        new_a(self.graph.add_node(Either::A(value)))
    }
    
    pub fn add_node_b(&mut self, value: B) -> BipartiteNodeIndexB<B> { 
        new_b(self.graph.add_node(Either::B(value)))
    }
    
    pub fn update_edge_a_to_b(&mut self, idx1: BipartiteNodeIndexA<A>, idx2: BipartiteNodeIndexB<B>, value: EA2B) -> BipartiteEdgeIndexAtoB<EA2B> {
        BipartiteEdgeIndexAtoB(self.graph.update_edge(idx1.0, idx2.0, Either::A(value)), PhantomData::default())
    }

    pub fn update_edge_b_to_a(&mut self, idx1: BipartiteNodeIndexB<B>, idx2: BipartiteNodeIndexA<A>, value: EB2A) -> BipartiteEdgeIndexBtoA<EA2B> {
        BipartiteEdgeIndexBtoA(self.graph.update_edge(idx1.0, idx2.0, Either::B(value)), PhantomData::default())
    }

    pub fn get_node_a(&self, idx: BipartiteNodeIndexA<A>) -> &A { 
        match &self.graph[idx.0] {
            Either::A(a) => a,
            Either::B(_) => unreachable!(),
        }
    }

    pub fn get_node_b(&self, idx: BipartiteNodeIndexB<B>) -> &B {
        match &self.graph[idx.0] {
            Either::A(_) => unreachable!(),
            Either::B(b) => b,
        }
    }

    pub fn get_node_mapped_index(&self, index: petgraph::graph::NodeIndex) -> Option<Either<BipartiteNodeIndexA<A>, BipartiteNodeIndexB<B>>> {
        self.graph.node_weight(index).map(|weight| weight.map(|a| new_a(index), |b| new_b(index)))
    }

    // Note: get_edge_* methods are not implemented as the weight type is wrapped in Either
    
    pub fn edges_directed_incoming_node_a(&self, idx: BipartiteNodeIndexA<A>) -> impl Iterator<Item = BipartiteEdgeBtoAReference<'_, B, A, EB2A>> {
        self.graph.edges_directed(idx.0, petgraph::Incoming).filter_map(|edge_ref: petgraph::graph::EdgeReference<'_, Either<EA2B, EB2A>>| {
            match edge_ref.weight() {
                Either::A(_) => None,
                Either::B(b2a) => Some(
                    BipartiteEdgeBtoAReference {
                        weight: b2a,
                        source: new_b(edge_ref.source()),
                        target: new_a(edge_ref.target()),
                    }
                ),
            }
        })
    }

    pub fn edges_directed_outgoing_node_a(&self, idx: BipartiteNodeIndexA<A>) -> impl Iterator<Item = BipartiteEdgeAtoBReference<'_, B, A, EA2B>> {
        self.graph.edges_directed(idx.0, petgraph::Outgoing).filter_map(|edge_ref: petgraph::graph::EdgeReference<'_, Either<EA2B, EB2A>>| {
            match edge_ref.weight() {
                Either::A(a2b) => Some(
                    BipartiteEdgeAtoBReference {
                        weight: a2b,
                        source: new_a(edge_ref.source()),
                        target: new_b(edge_ref.target()),
                    }
                ),
                Either::B(_) => None,
            }
        })
    }

    pub fn edges_directed_incoming_node_b(&self, idx: BipartiteNodeIndexB<B>) -> impl Iterator<Item = BipartiteEdgeAtoBReference<'_, B, A, EA2B>> {
        self.graph.edges_directed(idx.0, petgraph::Incoming).filter_map(|edge_ref: petgraph::graph::EdgeReference<'_, Either<EA2B, EB2A>>| {
            match edge_ref.weight() {
                Either::A(a2b) => Some(
                    BipartiteEdgeAtoBReference {
                        weight: a2b,
                        source: new_a(edge_ref.source()),
                        target: new_b(edge_ref.target()),
                    }
                ),
                Either::B(_) => None,
            }
        })
    }

    pub fn node_indices_with_no_directed_edges(&self, direction: petgraph::Direction) -> impl Iterator<Item = Either<BipartiteNodeIndexA<A>,BipartiteNodeIndexB<B>>> {
        self.graph.node_indices().filter_map(move |index| {
            if self.graph.edges_directed(index, direction).count() > 0 {
                None
            } else {
                let node = &self.graph[index];
                let mapped_either_index = node.map(|_| new_a(index), |_| new_b(index));
                Some(mapped_either_index)
            }            
        })
    }

    pub fn node_indices_with_no_directed_edges_map_a(&self, direction: petgraph::Direction) -> impl Iterator<Item = (BipartiteNodeIndexA<A>, &A)> {
        self.node_indices_with_no_directed_edges(direction).filter_map(|index| {
            index.map_a().map(|index_a| (*index_a, self.get_node_a(*index_a)))
        })
    }

    pub fn node_indices_with_no_directed_edges_map_b(&self, direction: petgraph::Direction) -> impl Iterator<Item = (BipartiteNodeIndexB<B>, &B)> {
        self.node_indices_with_no_directed_edges(direction).filter_map(|index| {
            index.map_b().map(|index_b| (*index_b, self.get_node_b(*index_b)))
        })
    }
    
    pub(crate) fn edges_directed_outgoing_node_b(&self, node_index_b: BipartiteNodeIndexB<B>) -> impl Iterator<Item = BipartiteEdgeBtoAReference<'_, B, A, EB2A>> {
        self.graph.edges_directed(node_index_b.0, petgraph::Outgoing).filter_map(|edge_ref: petgraph::graph::EdgeReference<'_, Either<EA2B, EB2A>>| {
            match edge_ref.weight() {
                Either::A(_) => None,
                Either::B(b2a) => Some(
                    BipartiteEdgeBtoAReference {
                        weight: b2a,
                        source: new_b(edge_ref.source()),
                        target: new_a(edge_ref.target()),
                    }
                ),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_add_node_a_and_b() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let node_a = graph.add_node_a("resource1");
        let node_b = graph.add_node_b("task1");
        let node_a2 = graph.add_node_a("resource2");
        let node_b2 = graph.add_node_b("task2");

        assert_eq!(node_a.0.index(), 0); // First node should be A type
        assert_eq!(node_b.0.index(), 1); // Second node should be B type
        assert_eq!(node_a2.0.index(), 2); // Third node should be A type
        assert_eq!(node_b2.0.index(), 3); // Fourth node should be B type
    }

    #[test]
    fn test_add_edge_a_to_b() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let node_a = graph.add_node_a("resource1");
        let node_b = graph.add_node_b("task1");

        graph.update_edge_a_to_b(node_a, node_b, ());

        assert!(graph.graph[node_a.0].is_a());
        assert!(graph.graph[node_b.0].is_b());
    }

    #[test]
    fn test_add_edge_b_to_a() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let node_a = graph.add_node_a("resource1");
        let node_b = graph.add_node_b("task1");

        graph.update_edge_b_to_a(node_b, node_a, ());
    }

    #[test]
    fn test_edges_directed_incoming_node_a() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");
        let resource2 = graph.add_node_a("resource2");

        // A→B edge from resource1 to task1
        graph.update_edge_a_to_b(resource1, task1, ());
        // B→A edge from task1 to resource2
        graph.update_edge_b_to_a(task1, resource2, ());

        let incoming_edges = graph.edges_directed_incoming_node_a(resource1);
        let incoming_count: usize = incoming_edges.count();
        assert_eq!(incoming_count, 0); // No incoming B→A edges to resource1
    }

    #[test]
    fn test_edges_directed_outgoing_node_b() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");
        let resource2 = graph.add_node_a("resource2");

        // A→B edge from resource1 to task1
        graph.update_edge_a_to_b(resource1, task1, ());
        // B→A edge from task1 to resource2
        graph.update_edge_b_to_a(task1, resource2, ());

        let outgoing_edges = graph.edges_directed_outgoing_node_b(task1);
        let outgoing_count: usize = outgoing_edges.count();
        assert_eq!(outgoing_count, 1); // Only task1 → resource2 (B→A)
    }

    #[test]
    fn test_edges_directed_incoming_node_b() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");
        let resource2 = graph.add_node_a("resource2");

        // A→B edge from resource1 to task1
        graph.update_edge_a_to_b(resource1, task1, ());
        // B→A edge from task1 to resource2
        graph.update_edge_b_to_a(task1, resource2, ());

        let incoming_edges = graph.edges_directed_incoming_node_b(task1);
        let incoming_count: usize = incoming_edges.count();
        assert_eq!(incoming_count, 1); // Only resource1 → task1 (A→B)
    }

    #[test]
    fn test_edges_directed_outgoing_node_a() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");
        let resource2 = graph.add_node_a("resource2");

        // A→B edge from resource1 to task1
        graph.update_edge_a_to_b(resource1, task1, ());
        // B→A edge from task1 to resource2
        graph.update_edge_b_to_a(task1, resource2, ());

        let outgoing_edges = graph.edges_directed_outgoing_node_a(resource1);
        let outgoing_count: usize = outgoing_edges.count();
        assert_eq!(outgoing_count, 1); // Only resource1 → task1 (A→B)
    }

    #[test]
    fn test_bipartite_edge_references() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");

        graph.update_edge_a_to_b(resource1, task1, ());

        // Test AtoBReference
        let a2b_edges = graph.edges_directed_outgoing_node_a(resource1).collect::<Vec<_>>();
        assert_eq!(a2b_edges.len(), 1);
        assert_eq!(a2b_edges[0].source.0.index(), resource1.0.index());
        assert!(a2b_edges[0].target.0.index() == task1.0.index());

        // Test BtoAReference
        let b2a_edges = graph.edges_directed_outgoing_node_b(task1).collect::<Vec<_>>();
        assert_eq!(b2a_edges.len(), 0);
    }

    #[test]
    fn test_multiple_edges_same_node() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let task1 = graph.add_node_b("task1");
        let resource1 = graph.add_node_a("resource1");
        let resource2 = graph.add_node_a("resource2");
        let resource3 = graph.add_node_a("resource3");

        // Multiple A→B edges from resource nodes to task1
        graph.update_edge_a_to_b(resource1, task1, ());
        graph.update_edge_a_to_b(resource2, task1, ());
        graph.update_edge_a_to_b(resource3, task1, ());

        // Multiple B→A edges from task1 to resource nodes
        graph.update_edge_b_to_a(task1, resource1, ());
        graph.update_edge_b_to_a(task1, resource2, ());

        let a2b_edges = graph.edges_directed_outgoing_node_a(resource1).collect::<Vec<_>>();
        assert_eq!(a2b_edges.len(), 1); // Only resource1 → task1

        let a2b_edges_task1 = graph.edges_directed_outgoing_node_a(resource2).collect::<Vec<_>>();
        assert_eq!(a2b_edges_task1.len(), 1); // Only resource2 → task1

        let b2a_edges = graph.edges_directed_outgoing_node_b(task1).collect::<Vec<_>>();
        assert_eq!(b2a_edges.len(), 2); // task1 → resource1 and task1 → resource2
    }

    #[test]
    fn test_node_indices_with_no_directed_edges() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");

        // task1 has an incoming edge from resource1
        graph.update_edge_a_to_b(resource1, task1, ());

        let isolated: Vec<_> = graph.node_indices_with_no_directed_edges(petgraph::Direction::Outgoing).collect();
        assert_eq!(isolated.len(), 1);
        let isolated_node = &isolated[0];
        assert!(isolated_node.is_b()); // task1 should be isolated (no outgoing edges)
    }

    #[test]
    fn test_map_generic_index_to_strict() {
        let mut graph = BipartiteGraph::<&str, &str, (), ()>::default();

        let resource1 = graph.add_node_a("resource1");
        let task1 = graph.add_node_b("task1");

        let either_idx = graph.get_node_mapped_index(resource1.0).unwrap();
        assert!(either_idx.is_a());

        let either_idx_task = graph.get_node_mapped_index(task1.0).unwrap();
        assert!(either_idx_task.is_b());
    }
}