use crate::cge::Allele::Neuron;
use crate::cge::{Network, Node};
use crate::genetic_algorithm::mutation::StructuralMutation;
use fnv::FnvHashMap;
use rand::distributions::StandardNormal;
use rand::{seq::SliceRandom, thread_rng, Rng};
use std::process;

pub const LEARNING_RATE_THRESHOLD: f32 = 0.0001;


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
        let nu: f32 = thread_rng().sample(StandardNormal) as f32;


        for mut node in &mut self.ann.genome {
            // Learning rate value of the current chromosome.
            let sigma: f32 = node.sigma;

            // denotes a separate draw from the standard normal distribution for each node.
            let nu_i: f32 = thread_rng().sample(StandardNormal) as f32;

            // Compute the learning rate matated value.
            let mut sigma_p: f32 = sigma * (tau_p * nu + tau * nu_i).exp() as f32;

            // Since standard deviations very close to zero are unwanted (they will have on average
            // a negligible effect), the following boundary rule is used to force step
            // sizes to be no smaller than a pre-defined threshold.
            if sigma_p < LEARNING_RATE_THRESHOLD {
                sigma_p = LEARNING_RATE_THRESHOLD;
            }

            // Compute a new mutated connection weight.
            let w_p: f32 = node.w + sigma_p * nu_i;

            // // Assign the new mutated learning rate value to the Node.
            // node.sigma = sigma_p;
            // // Assign the new mutated weight to the Node.
            // node.w = w_p;

            // Curtaining the weight and sigma values.
            // if sigma_p < -10.0 || w_p < -10.0 || sigma_p > 10.0 || w_p > 10.0 {
            if !(-10.0..=10.0).contains(&w_p) {
                // Do nothing.
                // if w_p > 10.0 { node.w = 10.0; }
                // else { node.w = -10.0; }
                // node.sigma = sigma_p;
            } else {
                // Assign the new mutated learning rate value to the Node.
                node.sigma = sigma_p;
                // Assign the new mutated weight to the Node.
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


    /// Returns the offspring of two Specimens.
    pub fn crossover(father: &Specimen<f32>, mother: &Specimen<f32>) -> Specimen<f32> {
        let mut specimen = father.clone();

        let (father, mother) = Specimen::sort_specimens_genome(father, mother);
        specimen.ann = Network::crossover(&father.ann, &mother.ann, father.fitness, mother.fitness);

        specimen.update();

        // This is a brand new born offspring so its fitness is null.
        specimen.fitness = 0.0;

        specimen
    }


    /// Sort the second genome according to the order of the first one.
    pub fn sort_specimens_genome(
        specimen_1: &Specimen<f32>,
        specimen_2: &Specimen<f32>,
    ) -> (Specimen<f32>, Specimen<f32>) {
        let genome_1 = &specimen_1.ann.genome;
        let genome_2 = &specimen_2.ann.genome;

        let genome_1_len: usize = genome_1.len();
        let genome_2_len: usize = genome_2.len();

        let mut genome_sorted: Vec<Node<f32>> = Vec::with_capacity(genome_1_len + genome_2_len);

        // Let's build a vector containing the GIN of each the Neurons in each genome.
        let n1_gin_vector: Vec<usize> = genome_1
            .iter()
            .filter_map(|n| {
                if let Neuron { .. } = n.allele {
                    Some(n.gin)
                } else {
                    None
                }
            })
            .collect();

        let n2_gin_vector: Vec<usize> = genome_2
            .iter()
            .filter_map(|n| {
                if let Neuron { .. } = n.allele {
                    Some(n.gin)
                } else {
                    None
                }
            })
            .collect();


        let ref_specimen;
        let mut other_specimen;

        let other_genome;

        let mut ref_gin_v: Vec<usize>;
        let other_gin_v: Vec<usize>;

        let other_neuron_gin_map: FnvHashMap<usize, usize>;

        if n1_gin_vector.len() >= n2_gin_vector.len() {
            ref_specimen = specimen_1;
            other_specimen = specimen_2.clone();

            other_genome = genome_2;

            ref_gin_v = n1_gin_vector;
            other_gin_v = n2_gin_vector;

            // ref_neuron_gin_map = Network::compute_neurons_gin_indices_map(&genome_1);
            other_neuron_gin_map = Network::compute_neurons_gin_indices_map(genome_2);
        } else {
            ref_specimen = specimen_2;
            other_specimen = specimen_1.clone();

            other_genome = genome_1;

            ref_gin_v = n2_gin_vector;
            other_gin_v = n1_gin_vector;

            // ref_neuron_gin_map = Network::compute_neurons_gin_indices_map(&genome_2);
            other_neuron_gin_map = Network::compute_neurons_gin_indices_map(genome_1);
        }

        ref_gin_v.reverse();
        // other_gin_v.reverse();


        let mut slice: Vec<Node<f32>>;


        for ref_neuron_gin in ref_gin_v {
            let gin_already_sorted: Vec<usize> = genome_sorted
                .iter()
                .filter_map(|n| {
                    if let Neuron { .. } = n.allele {
                        Some(n.gin)
                    } else {
                        None
                    }
                })
                .collect();

            if other_gin_v.contains(&ref_neuron_gin)
                && !gin_already_sorted.contains(&ref_neuron_gin)
            {
                let neuron_idx: usize = *other_neuron_gin_map
                    .get(&ref_neuron_gin)
                    .expect("\n@sort_genome:\n\t>> Fail to lookup ref_neuron_gin.");

                if gin_already_sorted.is_empty() {
                    slice = other_genome[neuron_idx..].to_vec();
                    genome_sorted.append(&mut slice);
                } else {
                    let end_idx: usize = *other_neuron_gin_map.get(&gin_already_sorted[0])
                        .expect("\n@sort_genome:\n\t>> Fail to lookup ref_neuron_gin in a non empty sorted genome.");

                    slice = other_genome[neuron_idx..end_idx].to_vec();
                    slice.append(&mut genome_sorted);
                    genome_sorted = slice;
                }
            }
        }

        other_specimen.ann.genome = genome_sorted;
        assert!(other_specimen.ann.is_valid());

        (ref_specimen.clone(), other_specimen)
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
    use crate::cge::{Source, TopologyKey};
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
    fn parametric_mutation_unscores() {
        let mut s = specimen();
        s.fitness = 1.0;
        s.settle();
        let accepted = s.accepted.clone();
        s.parametric_mutation();
        assert!(s.fitness.is_nan());
        assert_eq!(s.accepted, accepted);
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

    /// The spec's three "one operator per call" cases.
    fn is_one_operator(before: &TopologyKey, after: &TopologyKey) -> bool {
        let ids_before: BTreeSet<usize> = before.inputs.keys().copied().collect();
        let ids_after: BTreeSet<usize> = after.inputs.keys().copied().collect();
        let added: Vec<usize> = ids_after.difference(&ids_before).copied().collect();
        let removed: BTreeSet<usize> = ids_before.difference(&ids_after).copied().collect();
        let (b, a) = (total_inputs(before), total_inputs(after));

        if added.is_empty() && removed.is_empty() {
            return a == b + 1 || a + 1 == b;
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
}
