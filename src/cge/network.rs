//! A flexible encoding method enables one to design an efficient evolutionary
//! method that can evolve both the structures and weights of neural networks.
//! The genome in EANT2 is designed by taking this fact into consideration.
//!
//! A genome in EANT2 is a linear genome consisting of genes (nodes) that can take different forms (alleles).

use crate::activation::TransferFunctionTrait;
use crate::cge::node::Allele::*;
use crate::cge::node::{Node, Source, INPUT_NODE_DEPTH_VALUE, IOTA_INPUT_VALUE};
use crate::utils::create_parent_directory;
use fnv::{FnvHashMap, FnvHashSet};
use rand::{thread_rng, Rng};
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;

/// The representation of an Artificial Neural Network (ANN) using the Common Genetic Encoding
/// (CGE) (http://citeseerx.ist.psu.edu/viewdoc/summary?doi=10.1.1.70.8729).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Network<T> {
    // The linear genome is represented by a vector of Node.
    pub genome: Vec<Node<T>>,
    // This let us map the values of all Input Node. Used during the evaluation phase.
    // Those values are processed by the ReLu transfert function during evaluation time.
    pub input_map: Vec<T>,
    // Neuron value processed by a `Transfer Function`.
    pub neuron_map: Vec<T>,
    // Neuron index lookup table: <genome[i].id, index in self.genome>
    pub neuron_indices_map: FnvHashMap<usize, usize>,
    // The number of Output in this Network. It's a constant value as well.
    pub output_size: usize,
    // The hyperparameter `α` (alpha): neuron outputs (ISRU) saturate at ±1/√α, and inputs (ISRLU)
    // saturate at -1/√α for negative values.
    pub alpha: T,
}


impl Network<f32> {
    /// Generating the initial linear genome use the grow method by default.
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Network::new_simple(input_size, output_size)
    }


    /// Set the hyperparameter `α` (alpha): neuron outputs (ISRU) saturate at ±1/√α, and inputs
    /// (ISRLU) saturate at -1/√α for negative values.
    /// See [TransferFunctionTrait] for more information on the subject.
    pub fn set_alpha(&mut self, alpha: f32) {
        self.alpha = alpha;
    }


    /// Starting from simple initial structures is the way it is done by nature and most of the
    /// other evolutionary methods.
    pub fn new_simple(input_size: usize, output_size: usize) -> Self {
        let input_map: Vec<f32> = vec![0.0_f32; input_size];
        let mut genome: Vec<Node<f32>> = Vec::new();

        // Global Innovation Number is used to keep track of the Nodes to enable crossover
        // later during evolution.
        let mut gin: usize = 1;

        let iota_for_each_neuron: i32 = 1 - input_size as i32;
        for output in 0..output_size {
            let mut input_node_vector: Vec<Node<f32>> =
                Network::gen_input_node_vector(gin, &input_map);

            let neuron: Node<f32> = Node::new(
                Neuron { id: output },
                gin,
                Node::random_weight(),
                iota_for_each_neuron,
                0,
            );
            genome.push(neuron);
            gin += 1;

            genome.append(&mut input_node_vector);
            gin += input_size;
        }

        let neuron_map: Vec<f32> = vec![0.0_f32; output_size];
        let neuron_indices_map: FnvHashMap<usize, usize> = Network::compute_neuron_indices(&genome);

        Network {
            genome,
            input_map,
            neuron_map,
            neuron_indices_map,
            output_size,
            alpha: f32::ALPHA,
        }
    }


    /// Builds and returns a Network from a list of input value using the `grow` method.
    /// For a given maximum depth, the grow method produces linear genomes encoding neural networks
    /// of irregular shape because a node is assigned to a randomly generated neuron node having a
    /// random number of inputs or to a randomly selected input node.
    ///
    /// The grow method, adds more stochastic variation such that the depth of
    /// some (or all) branches may be smaller. Initial structures can also be chosen to be minimal,
    /// which is done in our experiments. This means that an initial network has no hidden layers
    /// or jumper connections, only 1 neuron per output with each of these connected to all inputs.
    /// Starting from simple initial structures is the way it is done by nature and most of the
    /// other evolutionary methods
    ///
    /// There is two important thing to notice here:
    /// * The order of the inputs is particularly important.
    /// * The weights of each input are randomly attributed.
    pub fn new_grow(input_vec: &[f32], output_size: usize) -> Self {
        let genome: Vec<Node<f32>> = Vec::new();
        let input_map: Vec<f32> = input_vec.to_vec();
        let neuron_map: Vec<f32> = Vec::with_capacity(output_size * 2);
        let neuron_indices_map: FnvHashMap<usize, usize> = Network::compute_neuron_indices(&genome);

        Network {
            genome,
            input_map,
            neuron_map,
            neuron_indices_map,
            output_size,
            alpha: f32::ALPHA,
        }
    }

    /// Builds and returns a Network from a list of input value using the `full` method.
    /// This method adds to the linear genome randomly generated neurons connected to all inputs
    /// until a node is at the maximum depth and then adds only random input nodes. This results in
    /// neural networks with symmetric structures where every branch of a tree-based program
    /// equivalent of the linear genome goes to the full maximum depth. In this method, except
    /// neurons at the maximum depth, all neurons are connected to a fixed number of neuron nodes.
    ///
    /// There is two important thing to notice here:
    /// * The order of the inputs is particularly important.
    /// * The weights of each input are randomly attributed.
    pub fn new_full(input_vec: &[f32], output_size: usize) -> Self {
        let genome: Vec<Node<f32>> = Vec::new();
        let input_map: Vec<f32> = input_vec.iter().map(|i| i.relu()).collect();
        let neuron_map: Vec<f32> = vec![];
        let neuron_indices_map: FnvHashMap<usize, usize> = Network::compute_neuron_indices(&genome);

        Network {
            genome,
            input_map,
            neuron_map,
            neuron_indices_map,
            output_size,
            alpha: f32::ALPHA,
        }
    }


    /// Builds and returns the genome from the research papers we use to implement EANT2.
    pub fn build_from_example() -> Self {
        Network::_build_parent1_from_example()
    }


    /// Builds and returns the parent 1's genome from the research papers we use to implement EANT2.
    pub fn _build_parent1_from_example() -> Self {
        let input_map = vec![1_f32, 1_f32];
        let neuron_map: Vec<f32> = vec![0.0; 4];
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 0.6, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 0.8, -1, 1),
            Node::new(Neuron { id: 3 }, 7, 0.9, -1, 2),
            Node::new(
                Input { label: 0 },
                8,
                0.1,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(
                Input { label: 1 },
                9,
                0.4,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(
                Input { label: 1 },
                3,
                0.5,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(Neuron { id: 2 }, 4, 0.2, -3, 1),
            Node::new(JumpForward { source_id: 3 }, 13, 0.3, IOTA_INPUT_VALUE, 2),
            Node::new(
                Input { label: 0 },
                5,
                0.7,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(
                Input { label: 1 },
                6,
                0.8,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(JumpRecurrent { source_id: 0 }, 12, 0.2, IOTA_INPUT_VALUE, 2),
        ];
        let neuron_indices_map: FnvHashMap<usize, usize> = Network::compute_neuron_indices(&genome);

        Network {
            genome,
            input_map,
            neuron_map,
            neuron_indices_map,
            output_size: 1,
            alpha: f32::ALPHA,
        }
    }


    /// Builds and returns the parent 2's genome from the research papers we use to implement EANT2.
    pub fn _build_parent2_from_example() -> Self {
        let input_map = vec![1_f32, 1_f32];
        let neuron_map: Vec<f32> = vec![0.0; 3];
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 0.8, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 1.0, -2, 1),
            Node::new(JumpRecurrent { source_id: 1 }, 10, 0.3, IOTA_INPUT_VALUE, 1),
            Node::new(
                Input { label: 0 },
                11,
                0.1,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(
                Input { label: 1 },
                3,
                0.7,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(Neuron { id: 2 }, 4, 0.9, -1, 1),
            Node::new(
                Input { label: 0 },
                5,
                0.5,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
            Node::new(
                Input { label: 1 },
                6,
                2.8,
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            ),
        ];
        let neuron_indices_map: FnvHashMap<usize, usize> = Network::compute_neuron_indices(&genome);

        Network {
            genome,
            input_map,
            neuron_map,
            neuron_indices_map,
            output_size: 1,
            alpha: f32::ALPHA,
        }
    }


    /// Returns a sub-network composed of one Neuron Node followed by randomly selected
    /// input Node from a vector of input.
    pub fn gen_random_subnetwork(
        neuron_id: usize,
        new_neuron_gin: usize,
        depth: u16,
        input_map: &[f32],
    ) -> Vec<Node<f32>> {
        let mut rng = thread_rng();

        // New hidden neurons connect to about 50% of the inputs, chosen at random, which makes
        // the search for new structures "more stochastic" (EANT2 2009).
        let mut labels: Vec<usize> = (0..input_map.len()).filter(|_| rng.gen_bool(0.5)).collect();
        if labels.is_empty() && !input_map.is_empty() {
            labels.push(rng.gen_range(0, input_map.len()));
        }

        let mut subgenome: Vec<Node<f32>> = Vec::with_capacity(1 + labels.len());
        // The weight of a new neuron is zero, so as not to disturb the network.
        subgenome.push(Node::new(
            Neuron { id: neuron_id },
            new_neuron_gin,
            0.0,
            1 - labels.len() as i32,
            depth + 1,
        ));
        for (k, &label) in labels.iter().enumerate() {
            let mut input = Node::new(
                Input { label },
                new_neuron_gin + 1 + k,
                Node::random_weight(),
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            );
            input.value = input_map[label];
            subgenome.push(input);
        }
        subgenome
    }


    /// Returns a vector of Input Node generated from a vector of value.
    fn gen_input_node_vector(neuron_gin: usize, input_vec: &[f32]) -> Vec<Node<f32>> {
        let mut input_node_vector: Vec<Node<f32>> = Vec::with_capacity(input_vec.len());

        let mut gin: usize = neuron_gin;
        for (i, v) in input_vec.iter().enumerate() {
            gin += 1;
            let mut input_node: Node<f32> = Node::new(
                Input { label: i },
                gin,
                Node::random_weight(),
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            );
            input_node.value = *v;

            input_node_vector.push(input_node);
        }
        input_node_vector
    }


    /// Returns the maximum depth of an artificial neural network.
    pub fn get_max_depth(genome: &[Node<f32>]) -> u16 {
        genome
            .iter()
            .map(|x| x.depth)
            .filter(|x| *x < INPUT_NODE_DEPTH_VALUE)
            .max()
            .unwrap_or(0_u16)
    }


    /// Compute the indexes of the Neuron in the linear genome so we can find them easily during
    /// the evaluation process. This function is meant to be call only once at init time.
    fn compute_neuron_indices(genome: &[Node<f32>]) -> FnvHashMap<usize, usize> {
        let mut neuron_indices_btmap: FnvHashMap<usize, usize> = FnvHashMap::default();
        for i in 0..genome.len() {
            if let Neuron { id } = genome[i].allele {
                neuron_indices_btmap.insert(id, i);
            }
        }
        neuron_indices_btmap
    }


    /// Compute the indices of each Neuron gin into a FnvHashMap lookup table.
    pub fn compute_neurons_gin_indices_map(genome: &[Node<f32>]) -> FnvHashMap<usize, usize> {
        let mut neurons_gin_indices_btmap: FnvHashMap<usize, usize> = FnvHashMap::default();

        for i in 0..genome.len() {
            if let Neuron { .. } = genome[i].allele {
                neurons_gin_indices_btmap.insert(genome[i].gin, i);
            }
        }
        neurons_gin_indices_btmap
    }


    /// Update a Network.
    pub fn update(&mut self) {
        self.update_network_attributes();
    }


    /// Update the attributes of the network.
    pub fn update_network_attributes(&mut self) {
        self.neuron_indices_map = Network::compute_neuron_indices(&self.genome);
    }


    /// Clears the recurrent state: every Neuron's previous output goes back to 0.
    pub(crate) fn reset_state(&mut self) {
        for node in self.genome.iter_mut().filter(|n| n.is_neuron()) {
            node.value = 0.0;
        }
    }


    /// Update the input vector.
    pub fn update_input(&mut self, input: &[f32]) {
        assert_eq!(self.input_map.len(), input.len());
        self.input_map = input.to_vec();
    }

    /// Evaluate a genome, using the values from `self.inputs`, and the current values of each
    /// `Allele::Neuron` of  `self.genome`.
    ///
    /// # Return
    ///
    /// The values associated to each outputs, in a Vec, in the same order as the outputs.
    ///
    pub fn evaluate(&mut self) -> Option<Vec<f32>> {
        // This function evaluates the genome like a stack machine, for right to left.
        //
        // The evaluation of each `Node`s mostly follows the order of `self.genome` (in reverse),
        // unless it meets `JumpForward` allele, in this case the algorithm will
        // evalute the sub-genome needed to get the output of the source neuron of the `JumpForward` node,
        // and then will continue its execution.

        // this stack represents the data-flow of the algorithm
        let mut neuron_input_stack: Vec<f32> = Vec::new();
        // map any neuron ID to its computed value.
        // this map serves 2 purposes:
        // * it tracks the IDs of each neuron processed in this evaluation
        // * it allows a quick lookup for it
        let mut neuron_id_to_value: FnvHashMap<usize, f32> = FnvHashMap::default();
        // build a lookup table: Neuron ID to neuron index in self.genome
        let mut neuron_id_to_idx: FnvHashMap<usize, usize> = FnvHashMap::default();
        for (i, node) in self.genome.iter().enumerate() {
            if let Neuron { id } = node.allele {
                neuron_id_to_idx.insert(id, i);
            }
        }
        // this stack keeps the node indices to compute,
        // it's updated during the evaluation of each node,
        // especially when evaluation a `JumpForward` allele
        let mut nodes_indices_to_process: Vec<usize> = (0..self.genome.len()).collect();
        // store the neuron ids we want to evaluate for JumpForwards
        // this helps us track if we were evaluating a subnetwork for a JF or not.
        let mut forward_in_process: Vec<usize> = Vec::new();

        'node_eval: while let Some(node_idx) = nodes_indices_to_process.pop() {
            let node = &self.genome[node_idx];
            match &node.allele {
                Input { label } => {
                    let input_value = self.input_map[*label].isrlu(self.alpha) * node.w;
                    neuron_input_stack.push(input_value);
                }
                JumpRecurrent { source_id } => {
                    // A recurrent connection carries the source neuron's previous output o(t-1)
                    // (CGE paper, Eq. 5), even if the source was already evaluated in this pass.
                    // `.value` is only updated after the whole pass, so it still holds o(t-1).
                    let source_node_idx = *neuron_id_to_idx.get(source_id)?;
                    let value = node.w * self.genome[source_node_idx].value;
                    neuron_input_stack.push(value);
                }
                JumpForward { source_id } => {
                    // fetch the ouput of the neuron source,
                    // if it's has already been evaluated, use it,
                    // otherwise first evaluate it by:
                    //  - moving the stack machine to the subnetwork needed to compute the neuron output
                    //  - re-try to evaluate this node
                    match neuron_id_to_value.get(source_id) {
                        None => {
                            // un-pop the current node, because we can not evaluate it right now
                            nodes_indices_to_process.push(node_idx);
                            // figure out wich node to evaluate before evaluating the current node.
                            let mut sub_network_indices: Vec<usize> = Vec::new();
                            let mut iota: i32 = 0;
                            let mut idx = *neuron_id_to_idx.get(source_id)?;
                            while iota != 1 && idx < self.genome.len() {
                                iota += self.genome[idx].iota;
                                sub_network_indices.push(idx);
                                idx += 1;
                            }
                            // append them to the node to evaluate list
                            nodes_indices_to_process.extend(sub_network_indices.iter());
                            // keep track of the current forward process
                            forward_in_process.push(*source_id);
                            continue 'node_eval;
                        }
                        // If we already computed the value of this neuron in this evaluation call
                        Some(neuron_value) => {
                            // To get here, either:
                            // * the neuron was already evalutated way before this step,
                            // * or we just evaluated it for this node
                            // If we did, we must pop out first stack value, as we are not interested
                            // in the sub-network output, by in the value of the root neuron of it.
                            let mut must_pop_stack = false;
                            if let Some(neuron_id) = forward_in_process.last() {
                                must_pop_stack = neuron_id == source_id;
                            }
                            if must_pop_stack {
                                let _ = neuron_input_stack.pop()?;
                                let _ = forward_in_process.pop()?;
                            }
                            // now we can process it
                            // `neuron_value` is already activated by the Neuron arm.
                            let value = node.w * neuron_value;
                            neuron_input_stack.push(value);
                        }
                    }
                }
                Neuron { id } => {
                    // Compute the output of this neuron, and update its value
                    let mut neuron_value: f32 = 0.;
                    let input_len = 1 - node.iota;
                    for _ in 0..input_len {
                        neuron_value += neuron_input_stack.pop()?;
                    }
                    // Bounded (ISRU, not ISRLU): an unbounded activation lets weighted paths
                    // compound until f32 overflows.
                    neuron_value = neuron_value.isru(self.alpha);
                    // stores it for jumping connection
                    neuron_id_to_value.insert(*id, neuron_value);
                    // store it as an input to the rest ro the genome
                    neuron_input_stack.push(neuron_value * node.w);
                }
                Bias => neuron_input_stack.push(node.w),
                NaN => {}
            }
        }
        // update the values of each neurons
        for node in self.genome.iter_mut() {
            if let Neuron { id } = node.allele {
                let value = *neuron_id_to_value.get(&id)?;
                node.value = value;
            }
        }
        Some(neuron_input_stack)
    }


    /// Returns the sub-network corresponding to JumpForward Node to be evaluated as slice of a
    /// Network.
    pub fn build_jf_slice(
        neuron_id: usize,
        neuron_index: usize,
        input_vec: &[Node<f32>],
    ) -> Vec<Node<f32>> {
        let input_len: usize = input_vec.len();
        let mut output_vec: Vec<Node<f32>> = Vec::with_capacity(input_len + 1);

        let mut i: usize = 0;
        let mut iota: i32 = 0;

        while iota != 1 && i < input_len {
            let node: Node<f32> = input_vec[i].clone();

            match node.allele {
                Neuron { .. } => {
                    iota += node.iota;
                }
                _ => {
                    iota += 1;
                }
            }

            output_vec.push(node);

            if i >= input_len {
                println!(
                    "@build_jf_slice:\n\t>> Genome end reached. Looking for N{} at index {}, but we reached index {} and nothing.",
                    neuron_id, neuron_index, i
                );
                Network::pretty_print(input_vec);
                panic!("@build_jf_slice:");
            }
            i += 1;
        }

        output_vec.shrink_to_fit();
        output_vec
    }


    /// Build a vector of GIN value from a slice.
    pub fn build_ref_input_subnetwork<'a>(genome: &[&'a Node<f32>]) -> Vec<&'a Node<f32>> {
        let genome_len: usize = genome.len();
        let mut inputs: Vec<&Node<f32>> = Vec::with_capacity(genome_len);

        let mut iota: i32 = genome[0].iota;
        let mut i: usize = 1;


        while iota != 1 && i < genome_len {
            let node: &Node<f32> = genome[i];

            match node.allele {
                Neuron { .. } => {
                    let mut iota_tmp = node.iota;
                    inputs.push(node);

                    i += 1;

                    while iota_tmp != 1 && i < genome_len {
                        let node: &Node<f32> = genome[i];
                        iota_tmp += node.iota;
                        i += 1;
                    }
                    iota += 1;
                }
                _ => {
                    i += 1;
                    iota += node.iota;
                    inputs.push(node);
                }
            }
        }

        inputs.dedup_by(|a, b| a.gin.eq(&b.gin));
        inputs
    }


    /// The spec's "fitter parent": a scored fitness beats NaN, a higher one beats a lower one,
    /// and the first argument wins a tie or two NaNs.
    pub(crate) fn first_is_fitter(fitness_1: f32, fitness_2: f32) -> bool {
        if fitness_1.is_nan() {
            fitness_2.is_nan()
        } else {
            fitness_2.is_nan() || fitness_1 >= fitness_2
        }
    }


    /// Third and last refactoring of the crossover operator !
    pub fn crossover(
        network_1: &Network<f32>,
        network_2: &Network<f32>,
        fitness_1: f32,
        fitness_2: f32,
    ) -> Network<f32> {
        // 1° Build each inputs sub-network into a HashMap and use a Vector to store order
        // information.
        // 2° Starting from the end, build each new and updated input sub-network corresponding to
        // the merge of the common original sub-networks (and remove duplicate during the process).
        // 3° Update Neuron's iotas using the sub-networks of inputs from (1).

        // From here on, `network_1` is the fitter parent.
        let (network_1, network_2) = if Network::first_is_fitter(fitness_1, fitness_2) {
            (network_1, network_2)
        } else {
            (network_2, network_1)
        };

        // Let's create sub-networks of each Neuron in each Network in one O(L) pass.
        let (n1_order, n1_output_gin_vector, n1_isn_btm) =
            Network::parse_subnetworks(network_1, "crossover: fitter parent genome does not parse");
        let (n2_order, n2_output_gin_vector, n2_isn_btm) =
            Network::parse_subnetworks(network_2, "crossover: second parent genome does not parse");

        // At this point we are going to recombine each sub-network and store them into a lookup
        // table (HashMap).
        let isn_merged_btm =
            Network::merge_and_update_subnetworks(&n1_order, &n2_order, &n1_isn_btm, &n2_isn_btm);

        // Both parents must share the same output Nodes in the same order.
        assert_eq!(
            n1_output_gin_vector, n2_output_gin_vector,
            "Inconsistency between Network output Nodes."
        );

        let mut gin_neuron_map: FnvHashMap<usize, &Node<f32>> =
            FnvHashMap::with_capacity_and_hasher(n1_order.len() + n2_order.len(), Default::default());
        for node in network_2.genome.iter().chain(network_1.genome.iter()) {
            if let Neuron { .. } = node.allele {
                gin_neuron_map.insert(node.gin, node);
            }
        }

        // At last we can recombine them.
        let genome =
            Network::recombine_subnetworks(&n1_output_gin_vector, &gin_neuron_map, &isn_merged_btm);

        let mut offspring = Network {
            genome,
            input_map: network_1.input_map.clone(),
            neuron_map: network_1.neuron_map.clone(),
            neuron_indices_map: FnvHashMap::default(),
            output_size: network_1.output_size,
            alpha: network_1.alpha,
        };

        // Finally, we need to update each Node's weight in order to prioritize the fittest ones.
        offspring.update_weights(&network_1.genome, &network_2.genome);
        // A new network has no previous outputs, whatever state its parents were in.
        offspring.reset_state();

        offspring.update();
        offspring
    }


    /// Parses `network` once in O(L) and returns `(neuron_order, output_gins, inputs_by_neuron_gin)`.
    fn parse_subnetworks<'a>(
        network: &'a Network<f32>,
        expect_msg: &str,
    ) -> (Vec<usize>, Vec<usize>, FnvHashMap<usize, Vec<&'a Node<f32>>>) {
        let parsed = network.parse().expect(expect_msg);
        let mut neuron_order: Vec<usize> = Vec::with_capacity(parsed.len());
        let mut output_gins: Vec<usize> = Vec::with_capacity(network.output_size);
        let mut inputs_subnetwork_btm: FnvHashMap<usize, Vec<&'a Node<f32>>> =
            FnvHashMap::with_capacity_and_hasher(parsed.len(), Default::default());

        for neuron in &parsed {
            let gin = network.genome[neuron.index].gin;
            neuron_order.push(gin);
            if neuron.parent.is_none() {
                output_gins.push(gin);
            }
            let mut inputs: Vec<&'a Node<f32>> = neuron
                .inputs
                .iter()
                .map(|&(pos, _)| &network.genome[pos])
                .collect();
            inputs.dedup_by(|a, b| a.gin == b.gin);
            inputs_subnetwork_btm.insert(gin, inputs);
        }

        (neuron_order, output_gins, inputs_subnetwork_btm)
    }


    /// Build a sub-network of inputs in a lookup table (HashMap) and store the order in a Vector.
    pub fn build_subnetworks_lookup_table(
        network: &Network<f32>,
    ) -> (Vec<usize>, FnvHashMap<usize, Vec<&Node<f32>>>) {
        let (neuron_order, _, inputs_subnetwork_btm) = Network::parse_subnetworks(
            network,
            "build_subnetworks_lookup_table: network genome does not parse",
        );
        (neuron_order, inputs_subnetwork_btm)
    }


    pub fn _pp_subnetworks_lookup_table(
        n_order: &[usize],
        hm: &FnvHashMap<usize, Vec<&Node<f32>>>,
    ) {
        for i in n_order {
            let sub_net = hm.get(i).unwrap();
            println!("NGin ({:^3}) :", i);
            Network::_pretty_print_refs(sub_net);
        }
    }


    /// Build new subnetwork.
    fn merge_and_update_subnetworks<'a>(
        n1_order: &[usize],
        n2_order: &[usize],
        n1_subnet_btm: &FnvHashMap<usize, Vec<&'a Node<f32>>>,
        n2_subnet_btm: &FnvHashMap<usize, Vec<&'a Node<f32>>>,
    ) -> FnvHashMap<usize, Vec<&'a Node<f32>>> {
        let mut btm_merged: FnvHashMap<usize, Vec<&'a Node<f32>>> =
            FnvHashMap::with_capacity_and_hasher(n1_order.len() + n2_order.len(), Default::default());

        for &node_gin in n1_order {
            let sub_net_1 = n1_subnet_btm.get(&node_gin).map_or(&[][..], Vec::as_slice);
            let sub_net_2 = n2_subnet_btm.get(&node_gin).map_or(&[][..], Vec::as_slice);
            btm_merged.insert(node_gin, Network::merge_input_subnetworks(sub_net_1, sub_net_2));
        }

        for &node_gin in n2_order {
            if !btm_merged.contains_key(&node_gin) {
                let sub_net_2 = n2_subnet_btm.get(&node_gin).map_or(&[][..], Vec::as_slice);
                btm_merged.insert(node_gin, Network::merge_input_subnetworks(&[], sub_net_2));
            }
        }

        btm_merged
    }


    /// Merges one Neuron's direct inputs from both parents; `sub_net_1` is the fitter parent's.
    /// Two inputs with the same gin or the same source are one edge: the fitter parent's is kept.
    fn merge_input_subnetworks<'a>(
        sub_net_1: &[&'a Node<f32>],
        sub_net_2: &[&'a Node<f32>],
    ) -> Vec<&'a Node<f32>> {
        // Fist we need to separate the inputs and neurons Node of each sub-network.
        // So we gather all the I, JF, JR and B on one side and all the N in the other side.
        let (sub_net_of_input_1, sub_net_of_neuron_1) =
            Network::separate_input_and_neuron_from_a_subnetwork(sub_net_1);
        let (sub_net_of_input_2, mut sub_net_of_neuron_2) =
            Network::separate_input_and_neuron_from_a_subnetwork(sub_net_2);

        let mut gins: FnvHashSet<usize> = sub_net_of_input_1.iter().map(|n| n.gin).collect();
        let mut sources: FnvHashSet<Option<Source>> =
            sub_net_of_input_1.iter().map(|n| n.allele.source()).collect();
        let mut sub_net_of_input_merged: Vec<&Node<f32>> = sub_net_of_input_1;
        for node in sub_net_of_input_2 {
            if !gins.contains(&node.gin) && !sources.contains(&node.allele.source()) {
                gins.insert(node.gin);
                sources.insert(node.allele.source());
                sub_net_of_input_merged.push(node);
            }
        }
        sub_net_of_input_merged.sort_by(|a, b| a.gin.cmp(&b.gin));

        // Next we need to focus on the Neuron Nodes.
        let mut sub_net_of_neuron_merged: Vec<&Node<f32>> = sub_net_of_neuron_1;
        sub_net_of_neuron_merged.append(&mut sub_net_of_neuron_2);

        // And then once again, we remove the duplicates.
        sub_net_of_neuron_merged.sort_by(|a, b| a.gin.cmp(&b.gin));
        sub_net_of_neuron_merged.dedup_by(|a, b| a.gin.eq(&b.gin));

        let mut merged_sub_net = sub_net_of_input_merged;
        merged_sub_net.append(&mut sub_net_of_neuron_merged);

        merged_sub_net
    }


    /// Separate input Node (I, JF and JR) and Neuron Node in two Vectors.
    fn separate_input_and_neuron_from_a_subnetwork<'a>(
        sub_net: &[&'a Node<f32>],
    ) -> (Vec<&'a Node<f32>>, Vec<&'a Node<f32>>) {
        // On one side we gather all the input Nodes: I, JF and JR.
        let input_nodes: Vec<&Node<f32>> = sub_net
            .iter()
            .filter_map(|n| {
                if let Neuron { .. } = n.allele {
                    None
                } else {
                    Some(*n)
                }
            })
            .collect();

        // And on the other side we gather only the Neuron ones.
        let neuron_nodes: Vec<&Node<f32>> = sub_net
            .iter()
            .filter_map(|n| {
                if let Neuron { .. } = n.allele {
                    Some(*n)
                } else {
                    None
                }
            })
            .collect();

        (input_nodes, neuron_nodes)
    }


    /// Recombine the sub-networks into a linear genome.
    fn recombine_subnetworks<'a>(
        output_node_gin_vector: &[usize],
        gin_neuron_map: &FnvHashMap<usize, &'a Node<f32>>,
        merged_sub_net_btm: &FnvHashMap<usize, Vec<&'a Node<f32>>>,
    ) -> Vec<Node<f32>> {
        let mut recombined_genome: Vec<Node<f32>> = Vec::new();
        Network::recombine_subnetworks_into(
            output_node_gin_vector,
            gin_neuron_map,
            merged_sub_net_btm,
            &mut recombined_genome,
        );
        recombined_genome
    }


    fn recombine_subnetworks_into<'a>(
        neuron_gins: &[usize],
        gin_neuron_map: &FnvHashMap<usize, &'a Node<f32>>,
        merged_sub_net_btm: &FnvHashMap<usize, Vec<&'a Node<f32>>>,
        out: &mut Vec<Node<f32>>,
    ) {
        for gin in neuron_gins {
            let mut neuron: Node<f32> = (*gin_neuron_map.get(gin).unwrap()).clone();
            let neurons_inputs = merged_sub_net_btm.get(gin).unwrap();

            neuron.iota = 1 - neurons_inputs.len() as i32;
            out.push(neuron);

            for &input_node in neurons_inputs {
                if let Neuron { .. } = input_node.allele {
                    Network::recombine_subnetworks_into(
                        &[input_node.gin],
                        gin_neuron_map,
                        merged_sub_net_btm,
                        out,
                    );
                } else {
                    out.push(input_node.clone());
                }
            }
        }
    }


    /// Recombine the sub-networks into a linear genome.
    fn _recombine_subnetworks_recursive<'a>(
        output_node_gin_vector: &[usize],
        gin_neuron_map: &FnvHashMap<usize, &'a Node<f32>>,
        merged_sub_net_hm: &FnvHashMap<usize, Vec<&'a Node<f32>>>,
    ) -> Vec<Node<f32>> {
        let mut recombined_genome: Vec<Node<f32>> = Vec::new();

        for gin in output_node_gin_vector {
            // println!("Looking for gin {}", gin);
            let _output_neuron_ref: &Node<f32> = gin_neuron_map.get(gin).unwrap();
            let mut output_neuron: Node<f32> = _output_neuron_ref.clone();

            let _neurons_input_ref: Vec<&Node<f32>> = merged_sub_net_hm.get(gin).unwrap().to_vec();
            let neurons_inputs: Vec<Node<f32>> =
                _neurons_input_ref.iter().map(|n| (*n).clone()).collect();

            // We update the iota of each output Neuron while passing by...
            output_neuron.iota = 1 - neurons_inputs.len() as i32;
            recombined_genome.push(output_neuron);

            for input_node in neurons_inputs {
                // println!("\tInput_node {}", input_node.gin);
                if let Neuron { .. } = input_node.allele {
                    let input_neuron_node = input_node.clone();

                    let mut recombined_sub_genome = Network::_recombine_subnetworks_recursive(
                        &[input_neuron_node.gin],
                        gin_neuron_map,
                        merged_sub_net_hm,
                    );

                    recombined_genome.append(&mut recombined_sub_genome);
                } else {
                    recombined_genome.push(input_node);
                }
            }
        }

        recombined_genome
    }


    /// Takes every gene's weight and step size from the fitter parent (`genome_1`) when it has
    /// that gin, otherwise from the other one.
    fn update_weights(&mut self, genome_1: &[Node<f32>], genome_2: &[Node<f32>]) {
        let fitter: FnvHashMap<usize, &Node<f32>> = genome_1.iter().map(|n| (n.gin, n)).collect();
        let other: FnvHashMap<usize, &Node<f32>> = genome_2.iter().map(|n| (n.gin, n)).collect();
        for node in &mut self.genome {
            let parent = fitter
                .get(&node.gin)
                .or_else(|| other.get(&node.gin))
                .expect("every gene of a child comes from a parent");
            node.w = parent.w;
            node.sigma = parent.sigma;
        }
    }


    /// Render an articial neural network to a dot file for a better visualization purpose.
    /// cf.: https://www.graphviz.org/documentation/.
    pub fn render_to_dot(
        &self,
        file_name: &str,
        graph_name: &str,
        print_jumper: bool,
        print_weight: bool,
    ) -> ::std::io::Result<()> {
        create_parent_directory(file_name)?;
        let f = File::create(file_name)?;
        {
            let mut writer = BufWriter::new(f);

            // Write header.
            writer.write_all(format!("digraph {} {{\n", graph_name).as_bytes())?;

            // Pretty printing setup.
            {
                let msg: String = "\trankdir=BT;\n\
                     \tsplines=spline;\n\
                     \tratio=1.0;\n\
                     \tremincross=true;\n\
                     \tnode [fixedsize=false, remincross=true];\
                     \n\n"
                    .to_string();
                writer.write_all(msg.as_bytes())?;

                // Print Inputs.
                let msg: String = "\tsubgraph cluster_0 {{\n\
                     \t\tcolor=white;\n\
                     \t\tnode [style=bold, color=orchid, shape=doublecircle];\n\
                     \t"
                .to_string();
                writer.write_all(msg.as_bytes())?;

                for i in 0..self.input_map.len() {
                    let msg: String = format!("I{} ", i);
                    writer.write_all(msg.as_bytes())?;
                }
                writer.write_all(";\n\t}\n".as_bytes())?;

                // Print Output Nodes.
                let msg: String = "\tsubgraph cluster_1 {{\n\
                     \t\tcolor=white;\n\
                     \t\tnode [style=bold, color=tomato, shape=doublecircle];\n\
                     \t"
                .to_string();
                writer.write_all(msg.as_bytes())?;

                for i in 0..self.output_size {
                    let msg: String = format!("N{} ", i);
                    writer.write_all(msg.as_bytes())?;
                }
                writer.write_all(";\n\t}\n\n".as_bytes())?;

                let mut empty: bool = true;

                if print_jumper {
                    // Paint JF.
                    let msg: String = "\tsubgraph cluster_2 {{\n\
                         \t\tcolor=white;\n\
                         \t\tnode [style=solid, color=cornflowerblue, shape=circle];\n\
                         \t"
                    .to_string();
                    writer.write_all(msg.as_bytes())?;

                    for node in &self.genome {
                        if let JumpForward { source_id } = node.allele {
                            empty = false;
                            let msg: String = format!("JF{} ", source_id);
                            writer.write_all(msg.as_bytes())?;
                        }
                    }
                    if !empty {
                        writer.write_all(";\n".as_bytes())?;
                    }
                    writer.write_all("\t}\n\n".as_bytes())?;

                    // Paint JR.
                    let msg: String = "\tsubgraph cluster_3 {{\n\
                         \t\tcolor=white;\n\
                         \t\tnode [style=solid, color=yellowgreen, shape=circle];\n\
                         \t"
                    .to_string();
                    writer.write_all(msg.as_bytes())?;

                    empty = true;
                    for node in &self.genome {
                        if let JumpRecurrent { source_id } = node.allele {
                            empty = false;
                            let msg: String = format!("JR{} ", source_id);
                            writer.write_all(msg.as_bytes())?;
                        }
                    }
                    if !empty {
                        writer.write_all(b";\n")?;
                    }
                    writer.write_all(b"\t}\n\n")?;
                }

                // Paint all Ouput Neuron Node on the same rank.
                writer.write_all(b"\t{{ rank=max; ")?;
                for i in 0..self.output_size {
                    let msg: String = format!("N{} ", i);
                    writer.write_all(msg.as_bytes())?;
                }
                writer.write_all("};\n".as_bytes())?;

                // Paint all input Node on the same rank.
                writer.write_all(b"\t{{ rank=min; ")?;
                for i in 0..self.input_map.len() {
                    let msg: String = format!("I{} ", i);
                    writer.write_all(msg.as_bytes())?;
                }
                writer.write_all("};\n".as_bytes())?;
            }

            let input_len: usize = self.genome.len();
            let input: &Vec<Node<f32>> = &self.genome;

            let mut stack: Vec<String> = Vec::with_capacity(input_len);

            for i in 0..input_len {
                let node: &Node<f32> = &input[input_len - i - 1];

                match node.allele {
                    Input { label } => {
                        stack.push(format!("I{label}", label = label));
                        if print_weight {
                            stack.push(format!("[label=\"{w:.3}\"]", w = node.w));
                        } else {
                            stack.push("[label=\"\"]".to_string());
                        }
                    }
                    JumpForward { source_id } => {
                        let _msg: String =
                            format!("    {t}{i}[label=\"{t}{i}\"];\n", t = "JF", i = source_id);
                        // writer.write(_msg.as_bytes())?;

                        if print_jumper {
                            stack.push(format!("JF{id}", id = source_id));
                        } else {
                            stack.push(format!("N{id}", id = source_id));
                        }
                        if print_weight {
                            stack.push(format!("[label=\"{w:.3}\"]", w = source_id));
                        } else {
                            stack.push("[label=\"\"]".to_string());
                        }
                    }
                    JumpRecurrent { source_id } => {
                        let _msg: String =
                            format!("    {t}{i}[label=\"{t}{i}\"];\n", t = "JR", i = source_id);
                        // writer.write(_msg.as_bytes())?;

                        if print_jumper {
                            stack.push(format!("JR{id}", id = source_id));
                        } else {
                            stack.push(format!("N{id}", id = source_id));
                        }
                        if print_weight {
                            stack.push(format!("[label=\"{w:.3}\"]", w = node.w));
                        } else {
                            stack.push("[label=\"\"]".to_string());
                        }
                    }
                    Neuron { id } => {
                        let neuron_input_number: usize = (1 - node.iota) as usize;
                        // println!("Dot {} {:#?}", neuron_input_number, node);

                        for _ in 0..neuron_input_number {
                            let msg: String = format!(
                                "    {x} -> N{id}{label};\n",
                                id = id,
                                label = stack.pop().expect("No more label in stack."),
                                x = stack.pop().expect("Empty stack."),
                            );

                            writer.write_all(msg.as_bytes())?;
                        }

                        stack.push(format!("N{id}", id = id));
                        if print_weight {
                            stack.push(format!("[label=\"{w:.3}\"]", w = node.w));
                        } else {
                            stack.push("[label=\"\"]".to_string());
                        }
                    }
                    Bias => {
                        stack.push("B".to_string());
                        if print_weight {
                            stack.push(format!("[label=\"{w:.3}\"]", w = node.w));
                        } else {
                            stack.push("[label=\"\"]".to_string());
                        }
                    }
                    NaN => {
                        // Do nothing because the is Not a Node.
                    }
                }
            }

            // println!("Stack = {:#?}", stack);
            // Close the graph repsentation.
            writer.write_all(b"}")?;
        } // the buffer is flushed once writer goes out of scope

        Ok(())
    }


    /// Pretty print the liear genome on a line.
    pub fn pretty_print(genome: &[Node<f32>]) {
        let mut acc: usize = 0;
        for genome_chunk in genome.chunks(20) {
            // Print roof.
            print!("+");
            for _ in 0..genome_chunk.len() {
                print!("{:^9}+", format!("{:-^9}", ""));
            }
            println!();

            // Print indices.
            print!("|");
            for i in 0..genome_chunk.len() {
                print!("{:^9}|", format!("[{:^4}]", acc + i));
            }
            println!();
            acc += genome_chunk.len();

            // The global innovation number.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!(" ({:^3})", node.gin));
            }
            println!();

            // Print Allele and ID.
            print!("|");
            for node in genome_chunk.iter() {
                match node.allele {
                    Input { label } => print!("{:^9}|", format!(" I{:<3}", label)),
                    Neuron { id } => print!("{:^9}|", format!(" N{:<3}", id)),
                    JumpForward { source_id } => print!("{:^9}|", format!(" JF{:<3}", source_id)),
                    JumpRecurrent { source_id } => print!("{:^9}|", format!(" JR{:<3}", source_id)),
                    NaN => print!("{:^9}|", format!(" X{:<3}", 'x')),
                    Bias => print!("{:^9}|", " B"),
                }
            }
            println!();

            // Print depths.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!("d{:<2}", node.depth));
            }
            println!();

            // Print weights.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!("w{:.3}", node.w));
            }
            println!();

            // Print iotas.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!("{:^3}({})", node.iota, 1 - node.iota));
            }
            println!();

            // Print floor.
            print!("+");
            for _ in 0..genome_chunk.len() {
                print!("{:^9}+", format!("{:-^9}", ""));
            }
            println!();

            // Print number of inputs.
            // print!("|");
            // for node in genome_chunk.iter() {
            //     print!("{:^9}|", format!("i#{:^3}", 1 - node.iota));
            // }
            // println!();
        }
    }

    /// Pretty print the liear genome on a line.
    pub fn _pretty_print_refs(genome: &[&Node<f32>]) {
        let mut acc: usize = 0;
        for genome_chunk in genome.chunks(20) {
            // Print roof.
            print!("+");
            for _ in 0..genome_chunk.len() {
                print!("{:^9}+", format!("{:-^9}", ""));
            }
            println!();

            // Print indices.
            print!("|");
            for i in 0..genome_chunk.len() {
                print!("{:^9}|", format!("[{:^4}]", acc + i));
            }
            println!();
            acc += genome_chunk.len();

            // The global innovation number.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!(" ({:^3})", node.gin));
            }
            println!();

            // Print Allele and ID.
            print!("|");
            for node in genome_chunk.iter() {
                match node.allele {
                    Input { label } => print!("{:^9}|", format!(" I{:<3}", label)),
                    Neuron { id } => print!("{:^9}|", format!(" N{:<3}", id)),
                    JumpForward { source_id } => print!("{:^9}|", format!(" JF{:<3}", source_id)),
                    JumpRecurrent { source_id } => print!("{:^9}|", format!(" JR{:<3}", source_id)),
                    NaN => print!("{:^9}|", format!(" X{:<3}", 'x')),
                    Bias => print!("{:^9}|", " B"),
                }
            }
            println!();

            // Print depths.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!("d{:<2}", node.depth));
            }
            println!();

            // Print weights.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!("w{:.3}", node.w));
            }
            println!();

            // Print iotas.
            print!("|");
            for node in genome_chunk.iter() {
                print!("{:^9}|", format!("{:^3}({})", node.iota, 1 - node.iota));
            }
            println!();

            // Print floor.
            print!("+");
            for _ in 0..genome_chunk.len() {
                print!("{:^9}+", format!("{:-^9}", ""));
            }
            println!();
        }
    }
}
