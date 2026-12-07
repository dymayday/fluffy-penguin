//! The structure of a linear genome: parsing, validity, topology keys and structural operators.

use crate::cge::network::Network;
use crate::cge::node::{Allele::*, Source};
#[cfg(test)]
use crate::cge::node::Node;
use fnv::{FnvHashMap, FnvHashSet};
use std::collections::BTreeMap;


/// One Neuron of a parsed genome.
pub(crate) struct ParsedNeuron {
    pub id: usize,
    /// Position of the Neuron gene.
    pub index: usize,
    /// One past the last gene of its sub-genome.
    pub end: usize,
    pub depth: u16,
    /// The parent Neuron's id; `None` for an output.
    pub parent: Option<usize>,
    /// Direct inputs as (genome position, source), in genome order.
    pub inputs: Vec<(usize, Source)>,
}


/// The structure of a network, ignoring gins, weights, values and gene order.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct TopologyKey {
    pub roots: Vec<usize>,
    /// Each Neuron's sorted direct inputs.
    pub inputs: BTreeMap<usize, Vec<Source>>,
}


impl TopologyKey {
    /// Same set of Neuron ids: one network derives from the other by changing connections only.
    pub(crate) fn is_similar(&self, other: &Self) -> bool {
        self.inputs.keys().eq(other.inputs.keys())
    }
}


impl Network<f32> {
    /// Parses the genome into its Neurons, in genome order. `None` if the sizes, the trees, the
    /// iotas, the input labels, the depths or the Neuron ids are malformed.
    pub(crate) fn parse(&self) -> Option<Vec<ParsedNeuron>> {
        let genome = &self.genome;
        let input_count = self.input_map.len();
        if self.output_size == 0 || input_count == 0 {
            return None;
        }

        let mut out: Vec<ParsedNeuron> = Vec::new();
        // (index into `out`, inputs still expected)
        let mut stack: Vec<(usize, i64)> = Vec::new();
        let mut ids: FnvHashSet<usize> = FnvHashSet::default();
        let mut roots: usize = 0;

        for (i, node) in genome.iter().enumerate() {
            let parent = stack.last().map(|&(p, _)| p);
            if let Some(top) = stack.last_mut() {
                top.1 -= 1;
            }

            if let Neuron { id } = node.allele {
                let arity = 1 - i64::from(node.iota);
                if arity < 1 || arity > (genome.len() - i - 1) as i64 {
                    return None;
                }
                let depth = match parent {
                    None => 0,
                    Some(p) => out[p].depth.checked_add(1)?,
                };
                if node.depth != depth || !ids.insert(id) {
                    return None;
                }
                let parent_id = parent.map(|p| out[p].id);
                match parent {
                    None => roots += 1,
                    Some(p) => out[p].inputs.push((i, Source::Neuron(id))),
                }
                out.push(ParsedNeuron { id, index: i, end: 0, depth, parent: parent_id, inputs: Vec::new() });
                stack.push((out.len() - 1, arity));
                // A Neuron closes once its inputs are parsed.
                continue;
            }

            let p = parent?;
            if node.iota != 1 {
                return None;
            }
            if let Input { label } = node.allele {
                if label >= input_count {
                    return None;
                }
            }
            out[p].inputs.push((i, node.allele.source()?));

            while let Some(&(p, 0)) = stack.last() {
                out[p].end = i + 1;
                stack.pop();
            }
        }

        if stack.is_empty() && roots == self.output_size {
            Some(out)
        } else {
            None
        }
    }


    /// Returns whether the genome is a well-formed network. Checks the structure first (so a
    /// malformed genome is never evaluated), then evaluates a copy. Changes nothing, prints nothing.
    pub fn is_valid(&self) -> bool {
        let parsed = match self.parse() {
            Some(parsed) => parsed,
            None => return false,
        };
        let depth: FnvHashMap<usize, u16> = parsed.iter().map(|n| (n.id, n.depth)).collect();
        for neuron in &parsed {
            let mut seen: FnvHashSet<Source> = FnvHashSet::default();
            for &(_, source) in &neuron.inputs {
                if !seen.insert(source) {
                    return false;
                }
                let jumper_ok = match source {
                    // Depth strictly decreases along every forward edge, so there is no cycle.
                    Source::Forward(s) => depth.get(&s).map_or(false, |&d| d > neuron.depth),
                    Source::Recurrent(s) => depth.contains_key(&s),
                    _ => true,
                };
                if !jumper_ok {
                    return false;
                }
            }
        }

        let mut copy = self.clone();
        copy.input_map = vec![1.0; self.input_map.len()];
        copy.evaluate().map_or(false, |output| output.len() == self.output_size)
    }


    /// The structure of this network. Panics if the genome does not parse.
    pub(crate) fn topology_key(&self) -> TopologyKey {
        let parsed = self.parse().expect("topology_key: the genome does not parse");
        let roots = parsed.iter().filter(|n| n.parent.is_none()).map(|n| n.id).collect();
        let inputs = parsed
            .into_iter()
            .map(|n| {
                let mut sources: Vec<Source> = n.inputs.into_iter().map(|(_, s)| s).collect();
                sources.sort();
                (n.id, sources)
            })
            .collect();
        TopologyKey { roots, inputs }
    }


    /// A network around `genome`, with every input at 0 and α = 1.
    #[cfg(test)]
    pub(crate) fn from_genome(genome: Vec<Node<f32>>, input_count: usize, output_size: usize) -> Self {
        let mut network = Network {
            genome,
            input_map: vec![0.0; input_count],
            neuron_map: Vec::new(),
            neuron_indices_map: FnvHashMap::default(),
            output_size,
            alpha: 1.0,
        };
        network.update();
        network
    }
}


#[cfg(test)]
pub(crate) mod genes {
    //! Short gene constructors for test fixtures. Weights are 1.0.
    use crate::cge::node::{Allele::*, Node, INPUT_NODE_DEPTH_VALUE};

    /// A Neuron with `inputs` direct inputs.
    pub fn n(id: usize, gin: usize, inputs: i32, depth: u16) -> Node<f32> {
        Node::new(Neuron { id }, gin, 1.0, 1 - inputs, depth)
    }
    pub fn i(label: usize, gin: usize) -> Node<f32> {
        Node::new(Input { label }, gin, 1.0, 1, INPUT_NODE_DEPTH_VALUE)
    }
    pub fn jf(source_id: usize, gin: usize, depth: u16) -> Node<f32> {
        Node::new(JumpForward { source_id }, gin, 1.0, 1, depth)
    }
    pub fn jr(source_id: usize, gin: usize, depth: u16) -> Node<f32> {
        Node::new(JumpRecurrent { source_id }, gin, 1.0, 1, depth)
    }
    pub fn b(gin: usize) -> Node<f32> {
        Node::new(Bias, gin, 1.0, 1, INPUT_NODE_DEPTH_VALUE)
    }
}


#[cfg(test)]
mod tests {
    use super::genes::*;
    use crate::cge::{Network, Node};

    fn net(genome: Vec<Node<f32>>, inputs: usize, outputs: usize) -> Network<f32> {
        Network::from_genome(genome, inputs, outputs)
    }

    #[test]
    fn topology_key_ignores_gin_weight_and_order() {
        let mut a = net(vec![n(0, 1, 2, 0), i(0, 2), i(1, 3)], 2, 1);
        a.genome[1].w = 0.3;
        let b = net(vec![n(0, 7, 2, 0), i(1, 8), i(0, 9)], 2, 1);
        assert_eq!(a.topology_key(), b.topology_key());

        let c = net(vec![n(0, 1, 1, 0), i(0, 2), n(1, 3, 1, 0), i(0, 4)], 1, 2);
        let d = net(vec![n(1, 3, 1, 0), i(0, 4), n(0, 1, 1, 0), i(0, 2)], 1, 2);
        let (kc, kd) = (c.topology_key(), d.topology_key());
        assert_eq!(kc.inputs, kd.inputs);
        assert_ne!(kc.roots, kd.roots);
    }

    /// `is_valid` must answer without changing the network, and without evaluating anything that
    /// could loop.
    fn assert_rejected_untouched(mut network: Network<f32>) {
        network.input_map = vec![0.7; network.input_map.len()];
        for node in network.genome.iter_mut() {
            node.value = 0.3;
        }
        let before = network.clone();
        assert!(!network.is_valid());
        assert_eq!(network, before);
    }

    #[test]
    fn is_valid_rejects_without_hanging() {
        // A cyclic JF: N0 reads its own output forward.
        assert_rejected_untouched(net(vec![n(0, 1, 1, 0), jf(0, 2, 1)], 1, 1));

        // N0[N2[I0]], N1[JF(2)] is valid; a JF with iota 2 is not.
        let genome = vec![n(0, 1, 1, 0), n(2, 2, 1, 1), i(0, 3), n(1, 4, 1, 0), jf(2, 5, 1)];
        assert!(net(genome.clone(), 1, 2).is_valid());
        let mut bad_iota = net(genome, 1, 2);
        bad_iota.genome[4].iota = 2;
        assert_rejected_untouched(bad_iota);

        // An input at the top level.
        assert_rejected_untouched(net(vec![n(0, 1, 1, 0), i(0, 2), i(0, 3)], 1, 1));
        // An input label out of range.
        assert_rejected_untouched(net(vec![n(0, 1, 1, 0), i(1, 2)], 1, 1));
    }

    #[test]
    fn is_valid_accepts_and_leaves_state() {
        let mut network = Network::build_from_example();
        network.input_map = vec![0.3, -0.7];
        network.evaluate();
        assert!(network.genome.iter().any(|n| n.is_neuron() && n.value != 0.0));
        let before = network.clone();
        assert!(network.is_valid());
        assert_eq!(network, before);
    }

    #[test]
    fn is_valid_rejects_duplicate_edges_and_bad_jumpers() {
        assert!(!net(vec![n(0, 1, 2, 0), i(0, 2), i(0, 3)], 1, 1).is_valid());
        assert!(!net(vec![n(0, 1, 2, 0), i(0, 2), jr(7, 3, 1)], 1, 1).is_valid());
        let jf_not_deeper = vec![n(0, 1, 2, 0), i(0, 2), n(1, 3, 2, 1), i(0, 4), jf(0, 5, 2)];
        assert!(!net(jf_not_deeper, 1, 1).is_valid());
        // Neuron(1), Forward(1) and Recurrent(1) are three different edges.
        let three_keys = vec![n(0, 1, 3, 0), n(1, 2, 1, 1), i(0, 3), jf(1, 4, 1), jr(1, 5, 1)];
        assert!(net(three_keys, 1, 1).is_valid());
    }
}
