use crate::cge::Network;
use crate::genetic_algorithm::mutation::StructuralMutation;
use rand::distributions::StandardNormal;
use rand::{seq::SliceRandom, thread_rng, Rng};
use std::process;

pub const LEARNING_RATE_THRESHOLD: f32 = 0.0001;
/// The largest step size. Weights stay within [-10, 10], so a wider step is never useful, and an
/// unbounded one can overflow to infinity and freeze its weight for good.
const MAX_SIGMA: f32 = 20.0;


/// A Specimen regroups all the attributes needed by the genetic algorithm of an individual.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Specimen<T> {
    pub input_size: usize,
    pub output_size: usize,
    /// The ANN.
    pub ann: Network<T>,
    /// Symbolizes how well an individual solves a problem.
    pub fitness: T,
    /// The (1+1) weight tuner's accepted state. Not saved: a loaded Specimen accepts its saved
    /// weights and fitness at the next settle.
    #[serde(skip, default = "Option::default")]
    accepted: Option<Accepted<T>>,
}


/// Every gene's `(w, sigma)`, in genome order, and the fitness they earned.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Accepted<T> {
    params: Vec<(T, T)>,
    fitness: T,
}

impl Specimen<f32> {
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Specimen {
            input_size,
            output_size,
            ann: Network::<f32>::new(input_size, output_size),
            fitness: f32::NAN,
            accepted: None,
        }
    }

    /// Build a Specimen from the example in our research papers.
    /// This corresponds to an ANN with 2 inputs and 1 output.
    pub fn new_from_example() -> Self {
        Specimen {
            input_size: 1_usize,
            output_size: 2_usize,
            ann: Network::<f32>::build_from_example(),
            fitness: f32::NAN,
            accepted: None,
        }
    }

    /// Build the 2nd Specimen from the example in our research papers.
    /// This corresponds to an ANN with 2 inputs and 1 output aswell.
    pub fn _new_from_example_2() -> Self {
        Specimen {
            input_size: 1_usize,
            output_size: 2_usize,
            ann: Network::<f32>::_build_parent2_from_example(),
            fitness: f32::NAN,
            accepted: None,
        }
    }

    /// Updates a Specimen's attibutes.
    pub fn update(&mut self) {
        self.ann.update();
    }

    /// Update the input vector.
    pub fn update_input(&mut self, input: &[f32]) {
        // assert_eq!(self.input_size.len(), input.len());
        self.ann.update_input(input);
    }

    /// Directly link to the ANN evaluation method.
    pub fn evaluate(&mut self) -> Vec<f32> {
        // pub fn evaluate(&mut self) -> Vec<f32> {
        self.ann
            .evaluate()
            .expect("Fail to evaluate this Individual.")
    }

    /// The exploitation phase researches the optimal weight of each Node in the current artificial
    /// neural network.
    pub fn parametric_mutation(&mut self) {
        // Number of chromosome defining the linear genome.
        let n: f32 = self.ann.genome.len() as f32;

        // The proportionality constant.
        let tau: f32 = 1.0 / (2.0 * n.sqrt()).sqrt();
        let tau_p: f32 = 1.0 / (2.0 * n).sqrt();

        // Denotes a draw from the standard normal distribution.
        let mut rng = thread_rng();
        let nu: f32 = rng.sample(StandardNormal) as f32;

        for node in &mut self.ann.genome {
            // Learning rate value of the current chromosome.
            let sigma: f32 = node.sigma;

            // Independent standard normal draws for step-size adaptation and the weight move.
            let nu_i: f32 = rng.sample(StandardNormal) as f32;
            let weight_nu: f32 = rng.sample(StandardNormal) as f32;

            // Compute the learning rate mutated value. Step sizes very close to zero have a
            // negligible effect, so they are kept above a threshold; they are also kept below
            // MAX_SIGMA, so they can't overflow.
            let sigma_p: f32 = (sigma * (tau_p * nu + tau * nu_i).exp())
                .max(LEARNING_RATE_THRESHOLD)
                .min(MAX_SIGMA);

            // Compute a new mutated connection weight.
            let w_p: f32 = node.w + sigma_p * weight_nu;

            // Always apply sigma_p so an oversized sigma can adapt even when w_p is out of bounds.
            node.sigma = sigma_p;
            if (-10.0..=10.0).contains(&w_p) {
                node.w = w_p;
            }
        }
        // These weights have not been scored yet.
        self.fitness = f32::NAN;
    }


    /// Settles the last try of the (1+1) weight tuner, then clears the recurrent state:
    /// 1. an unscored (NaN) try goes back to the accepted state, if any;
    /// 2. without an accepted state, the current one is accepted;
    /// 3. a fitness at least as good as the accepted one is accepted;
    /// 4. otherwise the try goes back to the accepted state.
    pub(crate) fn settle(&mut self) {
        let accept = match &self.accepted {
            _ if self.fitness.is_nan() => false,
            None => true,
            Some(accepted) => self.fitness >= accepted.fitness,
        };
        if accept {
            self.accepted = Some(Accepted {
                params: self.ann.genome.iter().map(|n| (n.w, n.sigma)).collect(),
                fitness: self.fitness,
            });
        } else if let Some(accepted) = &self.accepted {
            debug_assert_eq!(accepted.params.len(), self.ann.genome.len());
            for (node, &(w, sigma)) in self.ann.genome.iter_mut().zip(&accepted.params) {
                node.w = w;
                node.sigma = sigma;
            }
            self.fitness = accepted.fitness;
        }
        self.ann.reset_state();
    }


    /// One step of the (1+1) weight tuner: settles the last try, then proposes new weights if
    /// there is an accepted state to move from.
    pub(crate) fn exploit(&mut self) {
        self.settle();
        if self.accepted.is_some() {
            self.parametric_mutation();
        }
    }


    /// Applies exactly one structural operator, drawn uniformly among those that apply, and
    /// returns the updated `(gin, nn_id)` counters. The Specimen is then unscored.
    ///
    /// The network must be valid, `gin` at least every gin in it and `nn_id` above every Neuron id.
    pub fn structural_mutation(&mut self, gin: usize, nn_id: usize) -> (usize, usize) {
        use StructuralMutation::*;
        let mut operators = [AddSubNetwork, RemoveSubNetwork, AddConnection, RemoveConnection, AddBias];
        operators.shuffle(&mut thread_rng());
        for operator in operators.iter() {
            let applied = match operator {
                AddSubNetwork => self.ann.add_subnetwork(gin, nn_id),
                RemoveSubNetwork => self.ann.remove_subnetwork().then(|| (gin, nn_id)),
                AddConnection => self.ann.add_connection(gin).map(|g| (g, nn_id)),
                RemoveConnection => self.ann.remove_connection().then(|| (gin, nn_id)),
                AddBias => self.ann.add_bias(gin).map(|g| (g, nn_id)),
            };
            if let Some(counters) = applied {
                self.fitness = f32::NAN;
                self.accepted = None;
                return counters;
            }
        }
        panic!("no structural operator applies: invalid network or stale nn_id");
    }


    /// Returns the offspring of two Specimens: the union of their structures, with the fitter
    /// parent's genes on conflicts. The child is unscored.
    ///
    /// # Panics
    ///
    /// Like `Network::crossover`: if a parent's genome doesn't parse, or if the parents' outputs
    /// differ.
    pub fn crossover(father: &Specimen<f32>, mother: &Specimen<f32>) -> Specimen<f32> {
        Specimen {
            input_size: father.input_size,
            output_size: father.output_size,
            ann: Network::crossover(&father.ann, &mother.ann, father.fitness, mother.fitness),
            fitness: f32::NAN,
            accepted: None,
        }
    }


    /// Render the Specimen artificial neural network to a dot and svg file.
    pub fn render(
        &self,
        file_name: &str,
        graph_name: &str,
        print_jumper: bool,
        print_weights: bool,
    ) -> Option<process::Output> {
        let file_name_svg: &str = &String::from(file_name).replace(".dot", ".svg");
        self.ann
            .render_to_dot(file_name, graph_name, print_jumper, print_weights)
            .expect("Fail to render ANN to dot file.");

        let cmd_output = process::Command::new("dot")
            .arg(file_name)
            .arg("-Tsvg")
            .arg("-o")
            .arg(file_name_svg)
            .output()
            .unwrap_or_else(|_| panic!("Fail to render Specimen to dot/svg file: {}", file_name));
        // .unwrap_or_else(|e| panic!("failed to execute process: {}", e));
        Some(cmd_output)
    }


    /// Dump a Specimen into a file using 'Bincode' serialization.
    /// https://github.com/TyOverby/bincode
    pub fn save_to_file(&self, file_name: &str) {
        use crate::utils::create_parent_directory;
        use bincode::serialize_into;
        use std::fs::File;
        use std::io::BufWriter;


        create_parent_directory(file_name)
            .unwrap_or_else(|_| panic!("Fail to create the directory tree of: '{:?}'", file_name));
        let stream = BufWriter::new(
            File::create(file_name)
                .unwrap_or_else(|_| panic!("Fail to create file: '{:?}'", file_name)),
        );


        serialize_into(stream, &self).expect("Fail to serialize a Specimen into Bincode file.");
    }


    /// Load a Specimen from a Bincode file.
    /// https://github.com/TyOverby/bincode
    pub fn load_from_file(file_name: &str) -> Self {
        use bincode::deserialize_from;
        use std::fs::File;
        use std::io::BufReader;

        let stream = BufReader::new(
            File::open(file_name)
                .unwrap_or_else(|_| panic!("Fail to open file: '{:?}'", file_name)),
        );

        let specimen: Specimen<f32> =
            deserialize_from(stream).expect("Fail to deserialize a Specimen from Bincode file.");

        specimen
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cge::{Allele, Node, Source, TopologyKey};
    use std::collections::BTreeSet;

    /// `Specimen::new(1, 1)` with every weight at 0.5, so an evaluation on input 1 dirties it.
    fn specimen() -> Specimen<f32> {
        let mut s = Specimen::new(1, 1);
        for node in s.ann.genome.iter_mut() {
            node.w = 0.5;
        }
        s
    }

    fn params(s: &Specimen<f32>) -> Vec<(f32, f32)> {
        s.ann.genome.iter().map(|n| (n.w, n.sigma)).collect()
    }

    fn dirty(s: &mut Specimen<f32>) {
        s.update_input(&[1.0]);
        s.evaluate();
        assert!(s.ann.genome.iter().any(|n| n.is_neuron() && n.value != 0.0), "fixture not dirty");
    }

    fn assert_clean(s: &Specimen<f32>) {
        assert!(s.ann.genome.iter().filter(|n| n.is_neuron()).all(|n| n.value == 0.0));
    }

    /// Settles at `first`, then tries new params scored `second`; returns (specimen, old, new params).
    fn settle_then_try(first: f32, second: f32) -> (Specimen<f32>, Vec<(f32, f32)>, Vec<(f32, f32)>) {
        let mut s = specimen();
        s.fitness = first;
        s.settle();
        let old = params(&s);
        for node in s.ann.genome.iter_mut() {
            node.w += 0.5;
            node.sigma = 0.3;
        }
        let new = params(&s);
        s.fitness = second;
        dirty(&mut s);
        s.settle();
        assert_clean(&s);
        (s, old, new)
    }

    #[test]
    fn settle_rules() {
        // 1. NaN, no accepted state: nothing changes but the recurrent state.
        let mut s = specimen();
        let before = params(&s);
        dirty(&mut s);
        s.settle();
        assert_eq!(params(&s), before);
        assert!(s.fitness.is_nan());
        assert!(s.accepted.is_none());
        assert_clean(&s);

        // 2. Scored, no accepted state: accepted as is.
        let mut s = specimen();
        s.fitness = 1.0;
        dirty(&mut s);
        s.settle();
        assert_eq!(s.accepted, Some(Accepted { params: params(&s), fitness: 1.0 }));
        assert_clean(&s);

        // 3. Better: the new params are accepted.
        let (s, _, new) = settle_then_try(1.0, 2.0);
        assert_eq!(params(&s), new);
        assert_eq!(s.accepted, Some(Accepted { params: new, fitness: 2.0 }));

        // 4. Worse: back to the accepted state.
        let (s, old, _) = settle_then_try(1.0, 0.5);
        assert_eq!(params(&s), old);
        assert_eq!(s.fitness, 1.0);
        assert_eq!(s.accepted, Some(Accepted { params: old, fitness: 1.0 }));

        // 5. Unscored: back to the accepted state.
        let (s, old, _) = settle_then_try(1.0, f32::NAN);
        assert_eq!(params(&s), old);
        assert_eq!(s.fitness, 1.0);

        // 6. -inf then -inf: an equal score is accepted.
        let (s, _, new) = settle_then_try(f32::NEG_INFINITY, f32::NEG_INFINITY);
        assert_eq!(s.accepted, Some(Accepted { params: new, fitness: f32::NEG_INFINITY }));
    }

    #[test]
    fn parametric_mutation_keeps_sigma_finite() {
        let mut s = specimen();
        for node in s.ann.genome.iter_mut() {
            node.sigma = f32::MAX;
            node.w = 0.25;
        }
        let mut moved = false;
        for _ in 0..1000 {
            s.parametric_mutation();
            assert!(s.ann.genome.iter().all(|n| n.sigma.is_finite()), "sigma overflowed");
            moved |= s.ann.genome.iter().any(|n| n.w != 0.25);
        }
        assert!(moved, "the weights never moved");
    }

    #[test]
    fn parametric_mutation_unscores() {
        let mut s = specimen();
        s.fitness = 1.0;
        s.settle();
        let accepted = s.accepted.clone();
        s.parametric_mutation();
        assert!(s.fitness.is_nan());
        assert_eq!(s.accepted, accepted);
    }

    #[test]
    fn parametric_mutation_weight_step_is_unbiased() {
        // 2 inputs + 1 output -> n = 3 genes. Reusing nu_i for both sigma_p and w_p biases
        // E[Δw] to ~+0.67 * sigma (+0.067 here).
        let mut s = Specimen::new(2, 1);
        let trials = 40_000_usize;
        let (mut sum, mut up, mut down) = (0.0_f64, 0_usize, 0_usize);
        for _ in 0..trials {
            s.ann.genome[0].w = 0.0;
            s.ann.genome[0].sigma = 0.1;
            s.parametric_mutation();
            let step = s.ann.genome[0].w;
            sum += f64::from(step);
            up += (step > 0.0) as usize;
            down += (step < 0.0) as usize;
        }
        let mean = sum / trials as f64;
        assert!(mean.abs() < 0.01, "expected mean weight step ~0, got {}", mean);
        // A zero mean must come from real moves both ways, not from frozen weights.
        assert!(up > trials / 3 && down > trials / 3, "{} steps up, {} down", up, down);
    }

    #[test]
    fn parametric_mutation_updates_sigma_when_weight_out_of_range() {
        // Oversized sigma: w_p almost always falls outside [-10, 10], yet sigma must still update
        // while w stays unchanged.
        let mut s = Specimen::new(1, 1);
        let mut out_of_range = 0_usize;
        for _ in 0..50 {
            s.ann.genome[0].w = 0.0;
            s.ann.genome[0].sigma = 1_000_000.0;
            s.parametric_mutation();
            if s.ann.genome[0].w == 0.0 {
                out_of_range += 1;
                assert_ne!(
                    s.ann.genome[0].sigma, 1_000_000.0,
                    "sigma was not updated on an out-of-range weight proposal"
                );
                assert!(s.ann.genome[0].sigma >= LEARNING_RATE_THRESHOLD);
            }
        }
        assert!(out_of_range > 0, "expected at least one out-of-range proposal");

        // Undersized sigma at the boundary w = 10.0: out-of-range proposals still apply the floor.
        let mut boundary_oob = 0_usize;
        for _ in 0..100 {
            s.ann.genome[0].w = 10.0;
            s.ann.genome[0].sigma = 1e-6;
            s.parametric_mutation();
            if s.ann.genome[0].w == 10.0 {
                boundary_oob += 1;
                assert!(
                    s.ann.genome[0].sigma >= LEARNING_RATE_THRESHOLD,
                    "sigma floor not applied on out-of-range proposal: {}",
                    s.ann.genome[0].sigma
                );
            }
        }
        assert!(boundary_oob > 0, "expected at least one out-of-range boundary proposal");
    }

    fn total_inputs(key: &TopologyKey) -> usize {
        key.inputs.values().map(Vec::len).sum()
    }

    fn parent_of(key: &TopologyKey, id: usize) -> Option<usize> {
        key.inputs
            .iter()
            .find(|(_, inputs)| inputs.contains(&Source::Neuron(id)))
            .map(|(&parent, _)| parent)
    }

    /// Returns whether two sorted source lists differ by inserting or removing a single element.
    fn differs_by_one_source(before: &[Source], after: &[Source]) -> bool {
        let (short, long) = if after.len() == before.len() + 1 {
            (before, after)
        } else if before.len() == after.len() + 1 {
            (after, before)
        } else {
            return false;
        };
        let first_diff = short
            .iter()
            .zip(long.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(short.len());
        short[first_diff..] == long[first_diff + 1..]
    }

    /// The spec's three "one operator per call" cases.
    fn is_one_operator(before: &TopologyKey, after: &TopologyKey) -> bool {
        let ids_before: BTreeSet<usize> = before.inputs.keys().copied().collect();
        let ids_after: BTreeSet<usize> = after.inputs.keys().copied().collect();
        let added: Vec<usize> = ids_after.difference(&ids_before).copied().collect();
        let removed: BTreeSet<usize> = ids_before.difference(&ids_after).copied().collect();
        let (b, a) = (total_inputs(before), total_inputs(after));

        if added.is_empty() && removed.is_empty() {
            let changed: Vec<usize> = ids_before
                .iter()
                .copied()
                .filter(|id| before.inputs[id] != after.inputs[id])
                .collect();
            return changed.len() == 1
                && differs_by_one_source(&before.inputs[&changed[0]], &after.inputs[&changed[0]]);
        }
        if added.len() == 1 && removed.is_empty() {
            return a == b + 1 + after.inputs[&added[0]].len();
        }
        if !added.is_empty() {
            return false;
        }
        // One original sub-tree is gone: its top, plus everything under it.
        let tops: Vec<usize> = removed
            .iter()
            .copied()
            .filter(|&id| parent_of(before, id).map_or(true, |p| !removed.contains(&p)))
            .collect();
        if tops.len() != 1 {
            return false;
        }
        let top = tops[0];
        let mut subtree = BTreeSet::new();
        let mut todo = vec![top];
        while let Some(id) = todo.pop() {
            subtree.insert(id);
            todo.extend(before.inputs[&id].iter().filter_map(|s| match *s {
                Source::Neuron(child) => Some(child),
                _ => None,
            }));
        }
        if subtree != removed {
            return false;
        }
        // Survivors lose only the attachment and jumpers from removed ids; nobody gains anything.
        let parent = parent_of(before, top);
        ids_after.iter().all(|id| {
            let expected: Vec<Source> = before.inputs[id]
                .iter()
                .copied()
                .filter(|s| match *s {
                    Source::Neuron(child) => !(Some(*id) == parent && child == top),
                    Source::Forward(s) | Source::Recurrent(s) => !removed.contains(&s),
                    _ => true,
                })
                .collect();
            after.inputs[id] == expected
        })
    }

    #[test]
    fn structural_mutation_applies_one_operator() {
        for &inputs in &[1_usize, 4] {
            for _ in 0..250 {
                let (network, gin, nn_id) = Network::grown(inputs, 2);
                let mut s = Specimen::new(inputs, 2);
                s.ann = network;
                s.fitness = 1.0;
                s.settle();
                assert!(s.accepted.is_some());
                let before = s.ann.topology_key();

                let (new_gin, new_nn_id) = s.structural_mutation(gin, nn_id);

                let after = s.ann.topology_key();
                assert!(is_one_operator(&before, &after), "not one operator:\n{:?}\n{:?}", before, after);
                assert!(new_gin >= gin && new_nn_id >= nn_id);
                assert!(s.fitness.is_nan());
                assert!(s.accepted.is_none());
            }
        }
    }

    #[test]
    fn is_one_operator_rejects_multi_edit_same_neuron_set() {
        use std::collections::BTreeMap;
        let key = |roots: Vec<usize>, entries: Vec<(usize, Vec<Source>)>| -> TopologyKey {
            let mut inputs = BTreeMap::new();
            for (id, mut srcs) in entries {
                srcs.sort();
                inputs.insert(id, srcs);
            }
            TopologyKey { roots, inputs }
        };

        // Single add or single remove on one neuron is accepted.
        let base = key(vec![0], vec![(0, vec![Source::Input(0), Source::Input(1)])]);
        let added_one = key(vec![0], vec![(0, vec![Source::Input(0), Source::Input(1), Source::Bias])]);
        let removed_one = key(vec![0], vec![(0, vec![Source::Input(0)])]);
        assert!(is_one_operator(&base, &added_one));
        assert!(is_one_operator(&base, &removed_one));

        // Net +1 on one neuron, but replaced I1 with Bias + JR0 (two additions + one removal).
        let replaced_and_added = key(
            vec![0],
            vec![(0, vec![Source::Input(0), Source::Bias, Source::Recurrent(0)])],
        );
        assert!(!is_one_operator(&base, &replaced_and_added));

        // Net +1 across two neurons (N0 +2, N1 -1): must be rejected.
        let two_before = key(
            vec![0, 1],
            vec![
                (0, vec![Source::Input(0)]),
                (1, vec![Source::Input(0), Source::Input(1)]),
            ],
        );
        let two_after = key(
            vec![0, 1],
            vec![
                (0, vec![Source::Input(0), Source::Bias, Source::Recurrent(0)]),
                (1, vec![Source::Input(0)]),
            ],
        );
        assert!(!is_one_operator(&two_before, &two_after));
    }

    /// The crossover fixture (1 input): N0[I0, N1[I0, N3[I0]], N2[I0, JR3, JF3]], where A's JR3
    /// is gin 9 and B's is gin 13, and B also has N4[I0] under N0. A's genes all have w 0.1 and
    /// sigma 0.11; B's have 0.2 and 0.22.
    fn crossover_parents() -> (Specimen<f32>, Specimen<f32>) {
        use crate::cge::genes::{i, jf, jr, n};
        let shared = |jr_gin: usize, n0_inputs: i32| {
            vec![
                n(0, 1, n0_inputs, 0),
                i(0, 2),
                n(1, 3, 2, 1),
                i(0, 4),
                n(3, 7, 1, 2),
                i(0, 8),
                n(2, 5, 3, 1),
                i(0, 6),
                jr(3, jr_gin, 2),
                jf(3, 10, 2),
            ]
        };
        let parent = |mut genome: Vec<Node<f32>>, w: f32, sigma: f32| {
            for node in genome.iter_mut() {
                node.w = w;
                node.sigma = sigma;
            }
            let mut s = Specimen::new(1, 1);
            s.ann = Network::from_genome(genome, 1, 1);
            assert!(s.ann.is_valid());
            s
        };
        let a = parent(shared(9, 3), 0.1, 0.11);
        let mut b_genome = shared(13, 4);
        b_genome.extend(vec![n(4, 11, 1, 1), i(0, 12)]);
        let b = parent(b_genome, 0.2, 0.22);
        (a, b)
    }

    fn gins(s: &Specimen<f32>) -> BTreeSet<usize> {
        s.ann.genome.iter().map(|n| n.gin).collect()
    }

    /// The gins of N2's direct inputs, and N2's iota.
    fn n2_inputs(child: &Specimen<f32>) -> (BTreeSet<usize>, i32) {
        let parsed = child.ann.parse().expect("child parses");
        let n2 = parsed.iter().find(|n| n.id == 2).unwrap();
        let inputs = n2.inputs.iter().map(|&(position, _)| child.ann.genome[position].gin).collect();
        (inputs, child.ann.genome[n2.index].iota)
    }

    #[test]
    fn first_is_fitter_truth_table() {
        let nan = f32::NAN;
        for &(f1, f2) in &[(1.0, 1.0), (1.0, nan), (nan, nan), (1.0, 0.5)] {
            assert!(Network::first_is_fitter(f1, f2), "({}, {})", f1, f2);
        }
        for &(f1, f2) in &[(nan, 1.0), (0.5, 1.0)] {
            assert!(!Network::first_is_fitter(f1, f2), "({}, {})", f1, f2);
        }
    }

    #[test]
    fn crossover_dedups_by_source_and_keeps_fitter_genes() {
        let (mut a, mut b) = crossover_parents();
        a.fitness = 1.0;
        b.fitness = 1.0;
        a.settle();
        assert!(a.accepted.is_some());

        let child = Specimen::crossover(&a, &b);

        assert_eq!(n2_inputs(&child), ([6, 9, 10].iter().copied().collect(), -2));
        let in_a = gins(&a);
        for node in &child.ann.genome {
            let expected = if in_a.contains(&node.gin) { (0.1, 0.11) } else { (0.2, 0.22) };
            assert_eq!((node.w, node.sigma), expected, "gin {}", node.gin);
        }
        assert!(child.ann.genome.iter().any(|n| n.gin == 11) && child.ann.genome.iter().any(|n| n.gin == 12));
        assert!(child.ann.is_valid());
        assert!(child.fitness.is_nan());
        assert!(child.accepted.is_none());
    }

    #[test]
    fn crossover_takes_the_scored_parent_over_nan() {
        let (mut a, mut b) = crossover_parents();
        a.fitness = f32::NAN;
        b.fitness = 1.0;
        let in_b = gins(&b);
        for child in &[Specimen::crossover(&a, &b), Specimen::crossover(&b, &a)] {
            let jr3 = child.ann.genome.iter().find(|n| n.allele == Allele::JumpRecurrent { source_id: 3 }).unwrap();
            assert_eq!((jr3.gin, jr3.w, jr3.sigma), (13, 0.2, 0.22));
            for node in child.ann.genome.iter().filter(|n| in_b.contains(&n.gin)) {
                assert_eq!((node.w, node.sigma), (0.2, 0.22), "gin {}", node.gin);
            }
            assert!(child.ann.is_valid());
        }
    }

    #[test]
    fn crossover_child_starts_with_a_clean_recurrent_state() {
        let (mut a, mut b) = crossover_parents();
        a.fitness = 1.0;
        b.fitness = 0.5;
        for parent in [&mut a, &mut b].iter_mut() {
            parent.update_input(&[1.0]);
            parent.evaluate();
            assert!(parent.ann.genome.iter().any(|n| n.is_neuron() && n.value != 0.0), "parent not dirty");
        }

        let child = Specimen::crossover(&a, &b);

        assert!(child.ann.genome.iter().filter(|n| n.is_neuron()).all(|n| n.value == 0.0));
    }
}
