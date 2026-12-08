//! The structure of a linear genome: parsing, validity, topology keys and structural operators.

use crate::cge::network::Network;
use crate::cge::node::{Allele, Allele::*, Node, Source, INPUT_NODE_DEPTH_VALUE, IOTA_INPUT_VALUE};
use fnv::{FnvHashMap, FnvHashSet};
use rand::seq::{IndexedRandom, SliceRandom};
#[cfg(test)]
use rand::RngExt;
use std::collections::BTreeMap;
use std::ops::Range;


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


    /// Adds a new hidden Neuron, with weight 0, under a random Neuron P, connected to about half
    /// of the inputs. Returns the new `(gin, nn_id)`. `None` if the genome doesn't parse, if
    /// `nn_id` is already used, or if no Neuron's depth + 1 fits in `u16`.
    pub(crate) fn add_subnetwork(&mut self, gin: usize, nn_id: usize) -> Option<(usize, usize)> {
        let parsed = self.parse()?;
        if parsed.iter().any(|n| n.id == nn_id) {
            return None;
        }
        let parents: Vec<&ParsedNeuron> = parsed.iter().filter(|n| n.depth.checked_add(1).is_some()).collect();
        let parent = parents.choose(&mut rand::rng())?;
        let subgenome = Network::gen_random_subnetwork(nn_id, gin + 1, parent.depth, &self.input_map);
        let new_gin = gin + subgenome.len();
        self.genome[parent.index].iota -= 1;
        self.genome.splice(parent.end..parent.end, subgenome);
        self.update();
        Some((new_gin, nn_id + 1))
    }


    /// Removes a random hidden Neuron's sub-genome, and every jumper sourced from a removed Neuron.
    pub(crate) fn remove_subnetwork(&mut self) -> bool {
        let mut ids: Vec<usize> = match self.parse() {
            Some(parsed) => parsed.iter().filter(|n| n.parent.is_some()).map(|n| n.id).collect(),
            None => return false,
        };
        ids.shuffle(&mut rand::rng());
        self.remove_first_valid_subnetwork(&ids)
    }


    /// Tries to remove each hidden Neuron in `ids` in turn, each time from the original genome, and
    /// commits the first valid result.
    pub(crate) fn remove_first_valid_subnetwork(&mut self, ids: &[usize]) -> bool {
        let parsed = match self.parse() {
            Some(parsed) => parsed,
            None => return false,
        };
        let by_id: FnvHashMap<usize, &ParsedNeuron> = parsed.iter().map(|n| (n.id, n)).collect();
        // Precompute each neuron's jumper inputs once: only a neuron with jumpers (or `parent`)
        // can lose inputs when a sub-genome is removed.
        let jumper_targets: Vec<(&ParsedNeuron, Vec<(usize, usize)>)> = parsed
            .iter()
            .filter_map(|target| {
                let jumpers: Vec<(usize, usize)> = target
                    .inputs
                    .iter()
                    .filter_map(|&(position, source)| match source {
                        Source::Forward(s) | Source::Recurrent(s) => Some((position, s)),
                        _ => None,
                    })
                    .collect();
                if jumpers.is_empty() {
                    None
                } else {
                    Some((target, jumpers))
                }
            })
            .collect();

        'candidates: for h in ids {
            let hidden = match by_id.get(h) {
                Some(&hidden) => hidden,
                None => continue,
            };
            let parent = match hidden.parent.and_then(|p| by_id.get(&p)) {
                Some(&parent) => parent,
                None => continue,
            };
            // Removing the only input of a Neuron can never be valid.
            if parent.inputs.len() < 2 {
                continue;
            }

            let is_removed_pos = |pos: usize| pos >= hidden.index && pos < hidden.end;
            let is_removed_id = |id: usize| by_id.get(&id).map_or(false, |n| is_removed_pos(n.index));

            // Skip provably invalid candidates before allocating anything: any surviving neuron
            // that loses all of its inputs cannot produce a valid network.
            for (target, jumpers) in &jumper_targets {
                if is_removed_pos(target.index) {
                    continue;
                }
                let mut lost = usize::from(target.index == parent.index);
                for &(_, source_id) in jumpers {
                    if is_removed_id(source_id) {
                        lost += 1;
                    }
                }
                if lost >= target.inputs.len() {
                    continue 'candidates;
                }
            }

            let mut keep = vec![true; self.genome.len()];
            let mut delta = vec![0_i32; self.genome.len()];
            for k in &mut keep[hidden.index..hidden.end] {
                *k = false;
            }
            delta[parent.index] += 1;
            for (target, jumpers) in &jumper_targets {
                if is_removed_pos(target.index) {
                    continue;
                }
                for &(position, source_id) in jumpers {
                    if is_removed_id(source_id) {
                        keep[position] = false;
                        delta[target.index] += 1;
                    }
                }
            }

            // Only the kept genes are copied; the lookup table is rebuilt if the candidate is kept.
            let mut candidate = Network {
                genome: self
                    .genome
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| keep[k])
                    .map(|(k, node)| {
                        let mut node = node.clone();
                        node.iota += delta[k];
                        node
                    })
                    .collect(),
                input_map: self.input_map.clone(),
                neuron_map: self.neuron_map.clone(),
                neuron_indices_map: FnvHashMap::default(),
                output_size: self.output_size,
                alpha: self.alpha,
            };
            if candidate.is_valid() {
                candidate.update();
                *self = candidate;
                return true;
            }
        }
        false
    }


    /// Adds an Input, forward or recurrent connection with weight 0 to a random Neuron T.
    /// Returns the new gin.
    pub(crate) fn add_connection(&mut self, gin: usize) -> Option<usize> {
        #[derive(Clone, Copy)]
        enum Kind {
            Input,
            Forward,
            Recurrent,
        }

        let parsed = self.parse()?;
        let input_count = self.input_map.len();
        let neuron_count = parsed.len();
        let depth_by_id: FnvHashMap<usize, u16> = parsed.iter().map(|n| (n.id, n.depth)).collect();
        // `parse()` sets roots to depth 0 and each child to parent.depth + 1, so max_depth < neuron_count.
        let max_depth = parsed.iter().map(|n| n.depth as usize).max().unwrap_or(0);
        let mut deeper_than = vec![0_usize; max_depth + 1];
        for n in &parsed {
            deeper_than[n.depth as usize] += 1;
        }
        let mut deeper = 0_usize;
        for count in deeper_than.iter_mut().rev() {
            let at_depth = *count;
            *count = deeper;
            deeper += at_depth;
        }

        let mut candidates: Vec<(&ParsedNeuron, [Kind; 3], usize)> = Vec::new();
        for target in &parsed {
            let can_jump = target.depth.checked_add(1).is_some();
            let mut seen_inputs: FnvHashSet<usize> = FnvHashSet::default();
            let mut blocked_jf: FnvHashSet<usize> = FnvHashSet::default();
            let mut seen_jr: FnvHashSet<usize> = FnvHashSet::default();
            for &(_, source) in &target.inputs {
                match source {
                    Source::Input(label) if label < input_count => {
                        seen_inputs.insert(label);
                    }
                    Source::Neuron(id) | Source::Forward(id) if can_jump => {
                        if depth_by_id.get(&id).map_or(false, |&d| d > target.depth) {
                            blocked_jf.insert(id);
                        }
                    }
                    Source::Recurrent(id) if can_jump => {
                        if depth_by_id.contains_key(&id) {
                            seen_jr.insert(id);
                        }
                    }
                    _ => {}
                }
            }
            let mut kinds = [Kind::Input; 3];
            let mut len = 0;
            if seen_inputs.len() < input_count {
                kinds[len] = Kind::Input;
                len += 1;
            }
            if can_jump && blocked_jf.len() < deeper_than[target.depth as usize] {
                kinds[len] = Kind::Forward;
                len += 1;
            }
            if can_jump && seen_jr.len() < neuron_count {
                kinds[len] = Kind::Recurrent;
                len += 1;
            }
            if len > 0 {
                candidates.push((target, kinds, len));
            }
        }

        let mut rng = rand::rng();
        let &(target, kinds, len) = candidates.choose(&mut rng)?;
        let kind = *kinds[..len].choose(&mut rng)?;
        let present: FnvHashSet<Source> = target.inputs.iter().map(|&(_, s)| s).collect();
        let sources: Vec<Allele> = match kind {
            Kind::Input => (0..input_count)
                .filter(|&label| !present.contains(&Source::Input(label)))
                .map(|label| Input { label })
                .collect(),
            Kind::Forward => parsed
                .iter()
                .filter(|s| {
                    s.depth > target.depth
                        && !present.contains(&Source::Neuron(s.id))
                        && !present.contains(&Source::Forward(s.id))
                })
                .map(|s| JumpForward { source_id: s.id })
                .collect(),
            Kind::Recurrent => parsed
                .iter()
                .filter(|s| !present.contains(&Source::Recurrent(s.id)))
                .map(|s| JumpRecurrent { source_id: s.id })
                .collect(),
        };
        let allele = sources.choose(&mut rng)?.clone();
        let depth = match allele {
            Input { .. } => INPUT_NODE_DEPTH_VALUE,
            _ => target.depth + 1,
        };
        self.genome[target.index].iota -= 1;
        self.genome.insert(target.index + 1, Node::new(allele, gin + 1, 0.0, IOTA_INPUT_VALUE, depth));
        self.update();
        Some(gin + 1)
    }


    /// Removes a random non-Neuron direct input of a Neuron that has at least 2 inputs.
    pub(crate) fn remove_connection(&mut self) -> bool {
        let parsed = match self.parse() {
            Some(parsed) => parsed,
            None => return false,
        };
        let candidates: Vec<(usize, Vec<usize>)> = parsed
            .iter()
            .filter(|t| t.inputs.len() >= 2)
            .map(|t| {
                let removable = t
                    .inputs
                    .iter()
                    .filter(|&&(_, s)| !matches!(s, Source::Neuron(_)))
                    .map(|&(position, _)| position)
                    .collect::<Vec<usize>>();
                (t.index, removable)
            })
            .filter(|(_, removable)| !removable.is_empty())
            .collect();

        let mut rng = rand::rng();
        let (index, removable) = match candidates.choose(&mut rng) {
            Some(candidate) => candidate,
            None => return false,
        };
        let position = *removable.choose(&mut rng).expect("candidates have a removable input");
        self.genome.remove(position);
        self.genome[*index].iota += 1;
        self.update();
        true
    }


    /// Which genes pruning may remove, one entry per gene (all `false` if the genome doesn't parse): a
    /// direct input of a Neuron with at least 2 inputs that is either not a Neuron (Input, Bias or
    /// jumper), or a hidden Neuron whose sub-genome no jumper outside it reads. Removing such a gene
    /// is the same as setting its weight to 0.
    pub(crate) fn prunable(&self) -> Vec<bool> {
        let mut mask = vec![false; self.genome.len()];
        let parsed = match self.parse() {
            Some(parsed) => parsed,
            None => return mask,
        };
        let by_id: FnvHashMap<usize, &ParsedNeuron> = parsed.iter().map(|n| (n.id, n)).collect();
        let jumpers: Vec<(usize, usize)> = parsed
            .iter()
            .flat_map(|t| t.inputs.iter())
            .filter_map(|&(position, source)| match source {
                Source::Forward(s) | Source::Recurrent(s) => Some((position, s)),
                _ => None,
            })
            .collect();
        for target in parsed.iter().filter(|t| t.inputs.len() >= 2) {
            for &(position, source) in &target.inputs {
                mask[position] = match source {
                    Source::Neuron(id) => {
                        let hidden = by_id[&id];
                        let inside = |p: usize| p >= hidden.index && p < hidden.end;
                        !jumpers.iter().any(|&(p, s)| !inside(p) && by_id.get(&s).map_or(false, |n| inside(n.index)))
                    }
                    _ => true,
                };
            }
        }
        mask
    }


    /// This network without prunable gene `index` (and, for a hidden Neuron, its whole sub-genome),
    /// with the removed genome range. `None` if the gene isn't prunable.
    pub(crate) fn pruned(&self, index: usize) -> Option<(Network<f32>, Range<usize>)> {
        if !self.prunable().get(index).copied().unwrap_or(false) {
            return None;
        }
        let parsed = self.parse()?;
        let parent = parsed.iter().find(|t| t.inputs.iter().any(|&(p, _)| p == index))?.index;
        let end = parsed.iter().find(|h| h.index == index).map_or(index + 1, |h| h.end);
        let mut network = self.clone();
        network.genome[parent].iota += 1;
        network.genome.drain(index..end);
        network.update();
        if network.is_valid() {
            Some((network, index..end))
        } else {
            None
        }
    }


    /// Adds a Bias with weight 0 to a random Neuron that has none. Returns the new gin.
    pub(crate) fn add_bias(&mut self, gin: usize) -> Option<usize> {
        let parsed = self.parse()?;
        let targets: Vec<usize> = parsed
            .iter()
            .filter(|t| !t.inputs.iter().any(|&(_, s)| s == Source::Bias))
            .map(|t| t.index)
            .collect();
        let index = *targets.choose(&mut rand::rng())?;
        self.genome[index].iota -= 1;
        self.genome.insert(index + 1, Node::new(Bias, gin + 1, 0.0, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE));
        self.update();
        Some(gin + 1)
    }


    /// `Network::new` grown by 5 to 10 random add-sub-network or add-connection steps, with its
    /// `(gin, nn_id)`.
    #[cfg(test)]
    pub(crate) fn grown(input_count: usize, output_size: usize) -> (Self, usize, usize) {
        let mut rng = rand::rng();
        let mut network = Network::new(input_count, output_size);
        let mut gin = network.genome.iter().map(|n| n.gin).max().unwrap();
        let mut nn_id = output_size;
        for _ in 0..rng.random_range(5..11) {
            if rng.random_bool(0.5) {
                if let Some(g) = network.add_connection(gin) {
                    gin = g;
                    continue;
                }
            }
            let (g, n) = network.add_subnetwork(gin, nn_id).expect("add_subnetwork applies to a valid network");
            gin = g;
            nn_id = n;
        }
        (network, gin, nn_id)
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
    use crate::cge::network::Network;
    use crate::cge::node::{Allele::*, Node, INPUT_NODE_DEPTH_VALUE};

    /// N0[I0, B, N1[I1, JR(2), JR(1)], N2[I0], N3[N4[I1]], JF(4)] with 2 inputs and 1 output: N1 is
    /// prunable even though a jumper inside it reads it (JR(1)); N2 is read by the JR outside it; N3 is
    /// blocked only because its descendant N4 is read by the JF outside it.
    pub fn pruning_fixture() -> Network<f32> {
        Network::from_genome(
            vec![
                n(0, 1, 6, 0), i(0, 2), b(3),
                n(1, 4, 3, 1), i(1, 5), jr(2, 6, 2), jr(1, 13, 2),
                n(2, 7, 1, 1), i(0, 8),
                n(3, 9, 1, 1), n(4, 10, 1, 2), i(1, 11),
                jf(4, 12, 1),
            ],
            2,
            1,
        )
    }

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

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Op {
        AddSubNetwork,
        RemoveSubNetwork,
        AddConnection,
        RemoveConnection,
        AddBias,
    }

    /// Applies `op`; returns the new counters if it applied.
    fn apply(network: &mut Network<f32>, op: Op, gin: usize, nn_id: usize) -> Option<(usize, usize)> {
        match op {
            Op::AddSubNetwork => network.add_subnetwork(gin, nn_id),
            Op::RemoveSubNetwork => network.remove_subnetwork().then(|| (gin, nn_id)),
            Op::AddConnection => network.add_connection(gin).map(|g| (g, nn_id)),
            Op::RemoveConnection => network.remove_connection().then(|| (gin, nn_id)),
            Op::AddBias => network.add_bias(gin).map(|g| (g, nn_id)),
        }
    }

    #[test]
    fn operators_at_random_stay_valid() {
        use Op::*;
        for &inputs in &[1_usize, 4] {
            for &op in &[AddSubNetwork, RemoveSubNetwork, AddConnection, RemoveConnection, AddBias] {
                let mut applied = 0;
                for _ in 0..500 {
                    let (mut network, gin, nn_id) = Network::grown(inputs, 2);
                    let before = network.clone();
                    let counters = match apply(&mut network, op, gin, nn_id) {
                        Some(counters) => counters,
                        None => {
                            assert_eq!(network, before, "{:?} changed a network it didn't apply to", op);
                            continue;
                        }
                    };
                    applied += 1;
                    assert!(network.is_valid(), "{:?} built an invalid network", op);
                    let (len, old_len) = (network.genome.len(), before.genome.len());
                    match op {
                        AddSubNetwork => {
                            let k = len - old_len - 1;
                            assert!(k >= 1 && k <= inputs, "{} new inputs", k);
                            assert_eq!(counters.1, nn_id + 1);
                        }
                        AddConnection | AddBias => assert_eq!(len, old_len + 1),
                        RemoveConnection => assert_eq!(len + 1, old_len),
                        RemoveSubNetwork => {}
                    }
                }
                assert!(applied >= 1, "{:?} never applied with {} inputs", op, inputs);
            }
        }
    }

    #[test]
    fn remove_subnetwork_cascades_jumpers() {
        let genome = vec![
            n(0, 1, 4, 0),
            i(0, 2),
            n(1, 3, 2, 1),
            i(0, 4),
            n(2, 5, 1, 2),
            i(0, 6),
            jr(2, 7, 1),
            jf(2, 8, 1),
        ];
        let mut network = net(genome, 1, 1);
        assert!(network.remove_first_valid_subnetwork(&[1]));
        assert_eq!(network.genome.len(), 2);
        assert_eq!(network.genome[0].iota, 0);
        assert_eq!(network.genome[1].gin, 2);
        assert_eq!(network.neuron_indices_map, net(network.genome.clone(), 1, 1).neuron_indices_map);
    }

    #[test]
    fn remove_subnetwork_retries_from_original() {
        // Removing N1 also removes JR(1), which leaves N2 without inputs.
        let genome = vec![n(0, 1, 3, 0), i(0, 2), n(2, 3, 1, 1), jr(1, 4, 2), n(1, 5, 1, 1), i(0, 6)];
        let mut network = net(genome, 1, 1);
        let original = network.clone();
        assert!(!network.remove_first_valid_subnetwork(&[1]));
        assert_eq!(network, original);
        assert!(network.remove_first_valid_subnetwork(&[1, 2]));
        let expected = net(vec![n(0, 1, 2, 0), i(0, 2), n(1, 5, 1, 1), i(0, 6)], 1, 1);
        assert_eq!(network.topology_key(), expected.topology_key());
    }

    #[test]
    fn remove_connection_removes_by_position() {
        // N0's direct I0 shares gin 5 with N1's nested I0; only N0's may go.
        let genome = vec![n(0, 1, 2, 0), n(1, 2, 1, 1), i(0, 5), i(0, 5)];
        let mut network = net(genome, 1, 1);
        assert!(network.remove_connection());
        assert_eq!(network.genome.len(), 3);
        assert_eq!(network.genome[0].iota, 0);
        assert_eq!(network.topology_key(), net(vec![n(0, 1, 1, 0), n(1, 2, 1, 1), i(0, 5)], 1, 1).topology_key());
    }

    #[test]
    fn add_subnetwork_with_one_input_connects_it() {
        let mut network = Network::new(1, 1);
        assert_eq!(network.add_subnetwork(2, 1), Some((4, 2)));
        let n1 = network.genome.iter().find(|n| n.allele == crate::cge::Allele::Neuron { id: 1 }).unwrap();
        assert_eq!((n1.iota, n1.w), (0, 0.0));
        assert!(network.is_valid());
    }

    #[test]
    fn add_subnetwork_rejects_a_stale_nn_id() {
        let mut network = Network::new(1, 2);
        let before = network.clone();
        assert_eq!(network.add_subnetwork(4, 1), None);
        assert_eq!(network, before);
    }

    #[test]
    // Wall-clock tests are sized for debug builds, where the old quadratic code is about 10x over
    // the limit; optimized builds are too fast to tell the two apart.
    #[cfg_attr(not(debug_assertions), ignore = "sized for debug builds")]
    fn crossover_and_add_connection_scale_with_wide_neurons() {
        use std::time::{Duration, Instant};
        // One output with 40,000 direct inputs: a scan per input makes these take tens of seconds.
        let a = Network::new(40_000, 1);
        let mut b = a.clone();
        assert_eq!(b.add_bias(40_001), Some(40_002));
        let mut full = a.clone();

        let start = Instant::now();
        let child = Network::crossover(&a, &b, 1.0, 1.0);
        // Every input is connected already: only JR(0) can be added.
        assert_eq!(full.add_connection(40_001), Some(40_002));
        let elapsed = start.elapsed();

        assert_eq!(child.genome.len(), 40_002);
        assert!(elapsed < Duration::from_secs(2), "took {:?}", elapsed);
    }

    #[test]
    // Wall-clock tests are sized for debug builds, where the old quadratic code is about 10x over
    // the limit; optimized builds are too fast to tell the two apart.
    #[cfg_attr(not(debug_assertions), ignore = "sized for debug builds")]
    fn add_connection_scales_with_many_neurons() {
        use std::time::{Duration, Instant};
        // 1 output with 4,000 hidden children, 4 inputs: an O(M^2) scan over neurons takes ~20 s.
        let hidden = 4_000_usize;
        let mut gin = 1_usize;
        let mut genome = Vec::with_capacity(1 + hidden * 2);
        genome.push(n(0, gin, hidden as i32, 0));
        gin += 1;
        for id in 1..=hidden {
            genome.push(n(id, gin, 1, 1));
            gin += 1;
            genome.push(i(0, gin));
            gin += 1;
        }
        let mut network = net(genome, 4, 1);

        let start = Instant::now();
        for _ in 0..10 {
            gin = network.add_connection(gin).expect("add_connection applies");
        }
        let elapsed = start.elapsed();

        assert_eq!(network.genome.len(), 1 + hidden * 2 + 10);
        assert!(network.is_valid());
        assert!(elapsed < Duration::from_secs(2), "took {:?}", elapsed);
    }

    #[test]
    // Wall-clock tests are sized for debug builds, where the old quadratic code is about 10x over
    // the limit; optimized builds are too fast to tell the two apart.
    #[cfg_attr(not(debug_assertions), ignore = "sized for debug builds")]
    fn crossover_scales_with_many_neurons() {
        use crate::genetic_algorithm::Specimen;
        use std::time::{Duration, Instant};

        // Two parents sharing 32,000 hidden neurons (64,001 genes): O(M*L) and O(M^2) paths take
        // ~17 s on a single crossover, while the linear implementation takes a fraction of a second.
        let hidden = 32_000_usize;
        let mut gin = 1_usize;
        let mut genome = Vec::with_capacity(1 + hidden * 2);
        genome.push(n(0, gin, hidden as i32, 0));
        gin += 1;
        for id in 1..=hidden {
            genome.push(n(id, gin, 1, 1));
            gin += 1;
            genome.push(i(0, gin));
            gin += 1;
        }
        let mut a = Specimen::new(4, 1);
        a.ann = net(genome, 4, 1);
        a.fitness = 1.0;
        let mut b = a.clone();
        b.ann.add_bias(gin).expect("add_bias applies");
        b.fitness = 0.5;

        let start = Instant::now();
        let child = Specimen::crossover(&a, &b);
        let elapsed = start.elapsed();

        assert_eq!(child.ann.genome.len(), 1 + hidden * 2 + 1);
        assert!(elapsed < Duration::from_secs(2), "took {:?}", elapsed);
    }

    #[test]
    // Wall-clock tests are sized for debug builds, where the old quadratic code is about 10x over
    // the limit; optimized builds are too fast to tell the two apart.
    #[cfg_attr(not(debug_assertions), ignore = "sized for debug builds")]
    fn remove_subnetwork_skips_emptied_neurons_before_allocating() {
        use std::time::{Duration, Instant};

        // N0 has 40,000 direct inputs plus 1,600 hidden pairs (H_k[I0], D_k[JR(H_k)]).
        // Trying to remove any H_k empties D_k; skipping provably invalid candidates before
        // allocating/cloning the genome keeps this instant instead of cloning 40,000+ genes 1,600 times.
        let inputs = 40_000_usize;
        let pairs = 1_600_usize;
        let mut gin = 1_usize;
        let mut genome = Vec::with_capacity(1 + inputs + pairs * 4);
        genome.push(n(0, gin, (inputs + pairs * 2) as i32, 0));
        gin += 1;
        for label in 0..inputs {
            genome.push(i(label, gin));
            gin += 1;
        }
        let mut bad_ids = Vec::with_capacity(pairs);
        for k in 0..pairs {
            let h_id = 1 + 2 * k;
            let d_id = 2 + 2 * k;
            bad_ids.push(h_id);
            genome.push(n(h_id, gin, 1, 1));
            gin += 1;
            genome.push(i(0, gin));
            gin += 1;
            genome.push(n(d_id, gin, 1, 1));
            gin += 1;
            genome.push(jr(h_id, gin, 2));
            gin += 1;
        }
        let mut network = net(genome, inputs, 1);

        let start = Instant::now();
        assert!(!network.remove_first_valid_subnetwork(&bad_ids));
        let elapsed = start.elapsed();

        assert!(elapsed < Duration::from_secs(1), "took {:?}", elapsed);
    }

    #[test]
    fn add_connection_handles_child_and_forward_from_same_neuron() {
        // N0 already has N1, JF(1), I0, and JR(0..=2); N1 and N2 have all their Inputs and JRs.
        // The only remaining valid connection in the entire network is JF(2) on N0.
        let genome = vec![
            n(0, 1, 6, 0),
            i(0, 2),
            jf(1, 7, 1),
            jr(0, 8, 1),
            jr(1, 9, 1),
            jr(2, 10, 1),
            n(1, 3, 5, 1),
            i(0, 4),
            jr(0, 11, 2),
            jr(1, 12, 2),
            jr(2, 13, 2),
            n(2, 5, 4, 2),
            i(0, 6),
            jr(0, 14, 3),
            jr(1, 15, 3),
            jr(2, 16, 3),
        ];
        let mut network = net(genome, 1, 1);
        assert!(network.is_valid());
        assert_eq!(network.add_connection(16), Some(17));
        assert!(network.is_valid());
        assert!(network.genome.iter().any(|g| g.gin == 17 && g.allele == crate::cge::Allele::JumpForward { source_id: 2 }));
        // Now every connection is saturated.
        assert_eq!(network.add_connection(17), None);
    }

    #[test]
    fn prunable_mask_follows_the_rules() {
        let network = pruning_fixture();
        assert!(network.is_valid());
        assert_eq!(
            network.prunable(),
            vec![false, true, true, true, true, true, true, false, false, false, false, false, true]
        );
    }

    /// Five successive outputs on fixed inputs, from the network's current state.
    fn outputs(network: &Network<f32>) -> Vec<Vec<f32>> {
        let mut network = network.clone();
        network.update_input(&[0.3, -0.7]);
        (0..5).map(|_| network.evaluate().expect("valid")).collect()
    }

    #[test]
    fn pruned_equals_zero_weight() {
        let mut networks = vec![pruning_fixture()];
        networks.extend((0..20).map(|_| Network::grown(2, 2).0));
        for mut network in networks {
            for (k, node) in network.genome.iter_mut().enumerate() {
                node.w = 0.1 * (k as f32 + 1.0) * if k % 2 == 0 { 1.0 } else { -1.0 };
            }
            let mask = network.prunable();
            let parsed = network.parse().expect("valid");
            for (index, &prunable) in mask.iter().enumerate() {
                let report = format!("index {} of {:?}", index, network.genome);
                if !prunable {
                    assert!(network.pruned(index).is_none(), "{}", report);
                    continue;
                }
                let (pruned, range) = network.pruned(index).expect(&report);
                assert!(pruned.is_valid(), "{}", report);
                let end = match parsed.iter().find(|p| p.index == index) {
                    Some(neuron) => neuron.end,
                    None => index + 1,
                };
                assert_eq!(range, index..end, "{}", report);
                let genes = |genome: &[Node<f32>]| genome.iter().map(|g| (g.allele.clone(), g.gin, g.w)).collect::<Vec<_>>();
                let kept: Vec<Node<f32>> = network.genome.iter().enumerate().filter(|(k, _)| !range.contains(k)).map(|(_, g)| g.clone()).collect();
                assert_eq!(genes(&pruned.genome), genes(&kept), "{}", report);
                let mut zeroed = network.clone();
                zeroed.genome[index].w = 0.0;
                assert_eq!(outputs(&pruned), outputs(&zeroed), "{}", report);
            }
        }
    }
}
