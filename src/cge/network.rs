//! CGE linear-genome artificial neural network evaluation, crossover, and DOT visualization.

use crate::activation::{self, DEFAULT_ALPHA};
use crate::cge::node::Allele::*;
use crate::cge::node::{INPUT_NODE_DEPTH_VALUE, IOTA_INPUT_VALUE, Node, Source};
use crate::error::{GenResult, render_error};
use fnv::{FnvHashMap, FnvHashSet};
use rand::{Rng, RngExt};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

type SubnetworkInputs<'a> = FnvHashMap<usize, Vec<&'a Node<f32>>>;
type ParsedSubnetworks<'a> = (Vec<usize>, Vec<usize>, SubnetworkInputs<'a>);

/// An Artificial Neural Network (ANN) encoded using the Common Genetic Encoding (CGE).
///
/// See Kassahun et al., *A Common Genetic Encoding for Both Direct and Indirect Encodings of
/// Networks* (<http://citeseerx.ist.psu.edu/viewdoc/summary?doi=10.1.1.70.8729>).
///
/// # Examples
///
/// ```
/// use fluffy_penguin::cge::Network;
///
/// let mut net = Network::new(2, 1);
/// net.update_input(&[0.5, -0.25]);
/// let out = net.evaluate();
/// assert_eq!(out.len(), 1);
/// assert!(out[0].is_finite());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Network<T> {
    /// The linear genome represented by a vector of [`Node`].
    pub(crate) genome: Vec<Node<T>>,
    /// Current sensory input vector fed to [`Input`](crate::cge::Allele::Input) genes.
    pub(crate) input_map: Vec<T>,
    /// Number of output neurons in the network.
    pub(crate) output_size: usize,
    /// Activation hyperparameter `α`: neuron outputs ([`activation::isru`]) saturate at `±1/√α`,
    /// and inputs ([`activation::isrlu`]) saturate at `-1/√α` for negative values.
    pub(crate) alpha: T,
}

impl<T> Network<T> {
    /// Returns the linear genome slice in evaluation order.
    pub fn genome(&self) -> &[Node<T>] {
        &self.genome
    }

    /// Returns the number of inputs expected by this network.
    pub fn input_size(&self) -> usize {
        self.input_map.len()
    }

    /// Returns the number of outputs produced by this network.
    pub fn output_size(&self) -> usize {
        self.output_size
    }

    /// Returns the input vector the network stores: the one given by the last
    /// [`update_input`](Network::update_input), which the next [`evaluate`](Network::evaluate)
    /// reads. All `0` for a freshly built network; [`reset_state`](Network::reset_state) keeps it.
    ///
    /// ```
    /// use fluffy_penguin::cge::Network;
    ///
    /// let mut net = Network::new(2, 1);
    /// assert_eq!(net.input(), [0.0, 0.0]);
    /// net.update_input(&[0.5, -0.25]);
    /// assert_eq!(net.input(), [0.5, -0.25]);
    /// ```
    pub fn input(&self) -> &[T] {
        &self.input_map
    }
}

impl Network<f32> {
    /// Creates a minimal network with `output_size` output neurons, each connected to all
    /// `input_size` inputs with random weights in `[-1.0, 1.0]`.
    ///
    /// # Panics
    ///
    /// Panics if `input_size == 0` or `output_size == 0`.
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Network::new_with_rng(input_size, output_size, &mut rand::rng())
    }

    /// Creates a minimal network drawing all initial weights from `rng`.
    pub(crate) fn new_with_rng<R: Rng>(input_size: usize, output_size: usize, rng: &mut R) -> Self {
        assert!(input_size >= 1, "input size should be >= 1.");
        assert!(output_size >= 1, "output size should be >= 1.");

        let input_map: Vec<f32> = vec![0.0_f32; input_size];
        let mut genome: Vec<Node<f32>> = Vec::with_capacity(output_size * (1 + input_size));
        let mut gin: usize = 1;
        let iota_for_each_neuron: i32 = 1 - input_size as i32;

        for output in 0..output_size {
            let mut input_node_vector = Network::gen_input_node_vector_with(gin, &input_map, rng);
            let neuron = Node::new(
                Neuron { id: output },
                gin,
                Node::random_weight_with(rng),
                iota_for_each_neuron,
                0,
            );
            genome.push(neuron);
            gin += 1;

            genome.append(&mut input_node_vector);
            gin += input_size;
        }

        Network {
            genome,
            input_map,
            output_size,
            alpha: DEFAULT_ALPHA,
        }
    }

    /// Returns the activation hyperparameter `α`.
    ///
    /// See [`activation::isru`] and [`activation::isrlu`].
    pub fn alpha(&self) -> f32 {
        self.alpha
    }

    /// Sets the activation hyperparameter `α`: neuron outputs ([`activation::isru`]) saturate at
    /// `±1/√α`, and inputs ([`activation::isrlu`]) saturate at `-1/√α` for negative values.
    /// `0.0` acts as the identity function.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` is negative, NaN, or infinite.
    pub fn set_alpha(&mut self, alpha: f32) {
        assert!(
            alpha.is_finite() && alpha >= 0.0,
            "alpha must be finite and non-negative, got {alpha}"
        );
        self.alpha = alpha;
    }

    /// Clears recurrent state by resetting every neuron's stored previous output back to `0.0`.
    pub fn reset_state(&mut self) {
        for node in self.genome.iter_mut().filter(|n| n.is_neuron()) {
            node.value = 0.0;
        }
    }

    /// Updates the sensory input vector fed to the next [`evaluate`](Self::evaluate) call.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != self.input_size()`.
    pub fn update_input(&mut self, input: &[f32]) {
        assert_eq!(
            self.input_map.len(),
            input.len(),
            "input length {} does not match network input_size {}",
            input.len(),
            self.input_map.len()
        );
        self.input_map.copy_from_slice(input);
    }

    /// Evaluates the network on the current inputs and recurrent state, returning one value per
    /// output neuron in output order.
    pub fn evaluate(&mut self) -> Vec<f32> {
        self.try_evaluate()
            .expect("valid network genome must evaluate cleanly")
    }

    /// Internal fallible O(L) depth-ordered evaluation used by [`evaluate`](Self::evaluate) and
    /// [`is_valid`](Self::is_valid).
    pub(crate) fn try_evaluate(&mut self) -> Option<Vec<f32>> {
        let parsed = self.parse()?;
        let mut neuron_id_to_idx: FnvHashMap<usize, usize> =
            FnvHashMap::with_capacity_and_hasher(parsed.len(), Default::default());
        let mut max_depth: usize = 0;
        for neuron in &parsed {
            neuron_id_to_idx.insert(neuron.id, neuron.index);
            max_depth = max_depth.max(neuron.depth as usize);
        }

        // Bucket parsed neuron indices by depth. Since `parse()` increments depth by 1 per level,
        // `max_depth < parsed.len()`, keeping both time and memory strictly O(L) even with deeply
        // nested overlapping forward jumpers.
        let mut by_depth: Vec<Vec<usize>> = vec![Vec::new(); max_depth + 1];
        for (pos, neuron) in parsed.iter().enumerate() {
            by_depth[neuron.depth as usize].push(pos);
        }

        let mut neuron_id_to_value: FnvHashMap<usize, f32> =
            FnvHashMap::with_capacity_and_hasher(parsed.len(), Default::default());

        // Evaluate from deepest neurons up to roots (depth 0): every child neuron (depth + 1) and
        // every valid JumpForward source (depth > target.depth) is computed strictly before it is
        // read, and each neuron is evaluated once.
        for level in by_depth.iter().rev() {
            for &pos in level {
                let neuron = &parsed[pos];
                let mut sum: f32 = 0.0;
                for &(input_idx, _) in &neuron.inputs {
                    let node = &self.genome[input_idx];
                    let contribution = match node.allele {
                        Input { label } => {
                            let raw = *self.input_map.get(label)?;
                            activation::isrlu(raw, self.alpha) * node.w
                        }
                        JumpRecurrent { source_id } => {
                            // A recurrent connection carries the source neuron's previous output
                            // o(t - 1) (CGE paper, Eq. 5). `.value` is only updated after the
                            // whole pass finishes.
                            let source_idx = *neuron_id_to_idx.get(&source_id)?;
                            node.w * self.genome[source_idx].value
                        }
                        JumpForward { source_id } => {
                            let source_idx = *neuron_id_to_idx.get(&source_id)?;
                            if self.genome[source_idx].depth <= neuron.depth {
                                return None;
                            }
                            let &source_val = neuron_id_to_value.get(&source_id)?;
                            node.w * source_val
                        }
                        Neuron { id } => {
                            let &child_val = neuron_id_to_value.get(&id)?;
                            child_val * node.w
                        }
                        Bias => node.w,
                    };
                    sum += contribution;
                }
                // Bounded (ISRU, not ISRLU): an unbounded activation lets weighted paths compound
                // until f32 overflows.
                let activated = activation::isru(sum, self.alpha);
                neuron_id_to_value.insert(neuron.id, activated);
            }
        }

        for neuron in &parsed {
            self.genome[neuron.index].value = neuron_id_to_value[&neuron.id];
        }

        // Return outputs in root (genome) order.
        let outputs: Vec<f32> = parsed
            .iter()
            .filter(|n| n.parent.is_none())
            .map(|n| neuron_id_to_value[&n.id] * self.genome[n.index].w)
            .collect();
        Some(outputs)
    }

    /// Returns a sub-network composed of one hidden Neuron (weight `0.0`) followed by a random
    /// subset (~50%, at least 1) of Input nodes, together with the new `gin` counter.
    ///
    /// Returns `None` if `depth + 1` overflows `u16` or if the required GIN range
    /// `gin + 1..=gin + 1 + labels.len()` would overflow `usize`.
    pub(crate) fn gen_random_subnetwork_with<R: Rng>(
        neuron_id: usize,
        gin: usize,
        depth: u16,
        input_map: &[f32],
        rng: &mut R,
    ) -> Option<(Vec<Node<f32>>, usize)> {
        let child_depth = depth.checked_add(1)?;

        // New hidden neurons connect to about 50% of the inputs, chosen at random, which makes
        // the search for new structures "more stochastic" (EANT2 2009).
        let mut labels: Vec<usize> = (0..input_map.len()).filter(|_| rng.random_bool(0.5)).collect();
        if labels.is_empty() && !input_map.is_empty() {
            labels.push(rng.random_range(0..input_map.len()));
        }

        // Verify the entire GIN range fits before assigning any GINs.
        let new_gin = gin.checked_add(1 + labels.len())?;
        let new_neuron_gin = gin + 1;

        let mut subgenome: Vec<Node<f32>> = Vec::with_capacity(1 + labels.len());
        // The weight of a new neuron is zero, so as not to disturb the network.
        subgenome.push(Node::new(
            Neuron { id: neuron_id },
            new_neuron_gin,
            0.0,
            1 - labels.len() as i32,
            child_depth,
        ));
        for (k, &label) in labels.iter().enumerate() {
            let mut input = Node::new(
                Input { label },
                new_neuron_gin + 1 + k,
                Node::random_weight_with(rng),
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            );
            input.value = input_map[label];
            subgenome.push(input);
        }
        Some((subgenome, new_gin))
    }

    /// Returns a vector of Input nodes with weights drawn from `rng`.
    fn gen_input_node_vector_with<R: Rng>(
        neuron_gin: usize,
        input_vec: &[f32],
        rng: &mut R,
    ) -> Vec<Node<f32>> {
        let mut input_node_vector: Vec<Node<f32>> = Vec::with_capacity(input_vec.len());
        let mut gin: usize = neuron_gin;
        for (i, &v) in input_vec.iter().enumerate() {
            gin += 1;
            let mut input_node = Node::new(
                Input { label: i },
                gin,
                Node::random_weight_with(rng),
                IOTA_INPUT_VALUE,
                INPUT_NODE_DEPTH_VALUE,
            );
            input_node.value = v;
            input_node_vector.push(input_node);
        }
        input_node_vector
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

    /// The child of two networks: the union of their structures, aligned by GIN. On a shared GIN
    /// or a shared source key, the fitter parent's gene wins. The child has a clean recurrent
    /// state.
    pub(crate) fn crossover(
        network_1: &Network<f32>,
        network_2: &Network<f32>,
        fitness_1: f32,
        fitness_2: f32,
    ) -> Network<f32> {
        let (network_1, network_2) = if Network::first_is_fitter(fitness_1, fitness_2) {
            (network_1, network_2)
        } else {
            (network_2, network_1)
        };

        let (n1_order, n1_output_gin_vector, n1_isn_btm) =
            Network::parse_subnetworks(network_1, "crossover: fitter parent genome does not parse");
        let (n2_order, n2_output_gin_vector, n2_isn_btm) =
            Network::parse_subnetworks(network_2, "crossover: second parent genome does not parse");

        let isn_merged_btm =
            Network::merge_and_update_subnetworks(&n1_order, &n2_order, &n1_isn_btm, &n2_isn_btm);

        assert_eq!(
            n1_output_gin_vector, n2_output_gin_vector,
            "Inconsistency between Network output Nodes."
        );

        let mut gin_neuron_map: FnvHashMap<usize, &Node<f32>> =
            FnvHashMap::with_capacity_and_hasher(n1_order.len() + n2_order.len(), Default::default());
        for node in network_2.genome.iter().chain(network_1.genome.iter()) {
            if node.is_neuron() {
                gin_neuron_map.insert(node.gin, node);
            }
        }

        let genome =
            Network::recombine_subnetworks(&n1_output_gin_vector, &gin_neuron_map, &isn_merged_btm);

        let mut offspring = Network {
            genome,
            input_map: network_1.input_map.clone(),
            output_size: network_1.output_size,
            alpha: network_1.alpha,
        };

        offspring.update_weights(&network_1.genome, &network_2.genome);
        offspring.reset_state();
        offspring
    }

    /// Parses `network` once in O(L) and returns `(neuron_order, output_gins, inputs_by_neuron_gin)`.
    fn parse_subnetworks<'a>(network: &'a Network<f32>, expect_msg: &str) -> ParsedSubnetworks<'a> {
        let parsed = network.parse().expect(expect_msg);
        let mut neuron_order: Vec<usize> = Vec::with_capacity(parsed.len());
        let mut output_gins: Vec<usize> = Vec::with_capacity(network.output_size);
        let mut inputs_subnetwork_btm: SubnetworkInputs<'a> =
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

    fn merge_and_update_subnetworks<'a>(
        n1_order: &[usize],
        n2_order: &[usize],
        n1_subnet_btm: &SubnetworkInputs<'a>,
        n2_subnet_btm: &SubnetworkInputs<'a>,
    ) -> SubnetworkInputs<'a> {
        let mut btm_merged: SubnetworkInputs<'a> =
            FnvHashMap::with_capacity_and_hasher(n1_order.len() + n2_order.len(), Default::default());

        for &node_gin in n1_order {
            let sub_net_1 = n1_subnet_btm.get(&node_gin).map_or(&[][..], Vec::as_slice);
            let sub_net_2 = n2_subnet_btm.get(&node_gin).map_or(&[][..], Vec::as_slice);
            btm_merged.insert(node_gin, Network::merge_input_subnetworks(sub_net_1, sub_net_2));
        }

        for &node_gin in n2_order {
            btm_merged.entry(node_gin).or_insert_with(|| {
                let sub_net_2 = n2_subnet_btm.get(&node_gin).map_or(&[][..], Vec::as_slice);
                Network::merge_input_subnetworks(&[], sub_net_2)
            });
        }

        btm_merged
    }

    /// Merges one Neuron's direct inputs from both parents; `sub_net_1` is the fitter parent's.
    /// Two inputs with the same GIN or the same source are one edge: the fitter parent's is kept.
    fn merge_input_subnetworks<'a>(
        sub_net_1: &[&'a Node<f32>],
        sub_net_2: &[&'a Node<f32>],
    ) -> Vec<&'a Node<f32>> {
        let (sub_net_of_input_1, sub_net_of_neuron_1) =
            Network::separate_input_and_neuron_from_a_subnetwork(sub_net_1);
        let (sub_net_of_input_2, mut sub_net_of_neuron_2) =
            Network::separate_input_and_neuron_from_a_subnetwork(sub_net_2);

        let mut gins: FnvHashSet<usize> = sub_net_of_input_1.iter().map(|n| n.gin).collect();
        let mut sources: FnvHashSet<Source> =
            sub_net_of_input_1.iter().map(|n| n.allele.source()).collect();
        let mut sub_net_of_input_merged: Vec<&Node<f32>> = sub_net_of_input_1;
        for node in sub_net_of_input_2 {
            if !gins.contains(&node.gin) && !sources.contains(&node.allele.source()) {
                gins.insert(node.gin);
                sources.insert(node.allele.source());
                sub_net_of_input_merged.push(node);
            }
        }
        sub_net_of_input_merged.sort_by_key(|a| a.gin);

        let mut sub_net_of_neuron_merged: Vec<&Node<f32>> = sub_net_of_neuron_1;
        sub_net_of_neuron_merged.append(&mut sub_net_of_neuron_2);
        sub_net_of_neuron_merged.sort_by_key(|a| a.gin);
        sub_net_of_neuron_merged.dedup_by(|a, b| a.gin == b.gin);

        let mut merged_sub_net = sub_net_of_input_merged;
        merged_sub_net.append(&mut sub_net_of_neuron_merged);
        merged_sub_net
    }

    fn separate_input_and_neuron_from_a_subnetwork<'a>(
        sub_net: &[&'a Node<f32>],
    ) -> (Vec<&'a Node<f32>>, Vec<&'a Node<f32>>) {
        let mut input_nodes = Vec::new();
        let mut neuron_nodes = Vec::new();
        for &node in sub_net {
            if node.is_neuron() {
                neuron_nodes.push(node);
            } else {
                input_nodes.push(node);
            }
        }
        (input_nodes, neuron_nodes)
    }

    /// Iteratively recombines merged sub-networks into a preorder linear genome without risking
    /// call-stack overflow on deep networks.
    fn recombine_subnetworks<'a>(
        output_node_gin_vector: &[usize],
        gin_neuron_map: &FnvHashMap<usize, &'a Node<f32>>,
        merged_sub_net_btm: &SubnetworkInputs<'a>,
    ) -> Vec<Node<f32>> {
        enum Frame<'a> {
            Neuron(usize),
            Leaf(&'a Node<f32>),
        }

        let mut out: Vec<Node<f32>> = Vec::new();
        let mut stack: Vec<Frame<'a>> = output_node_gin_vector
            .iter()
            .rev()
            .map(|&gin| Frame::Neuron(gin))
            .collect();

        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Leaf(node) => out.push(node.clone()),
                Frame::Neuron(gin) => {
                    let mut neuron: Node<f32> = (*gin_neuron_map.get(&gin).unwrap()).clone();
                    let inputs = merged_sub_net_btm.get(&gin).unwrap();
                    neuron.iota = 1 - inputs.len() as i32;
                    out.push(neuron);

                    for &input_node in inputs.iter().rev() {
                        if input_node.is_neuron() {
                            stack.push(Frame::Neuron(input_node.gin));
                        } else {
                            stack.push(Frame::Leaf(input_node));
                        }
                    }
                }
            }
        }

        out
    }

    /// Takes every gene's weight from the fitter parent (`genome_1`) when it has that GIN,
    /// otherwise from `genome_2`.
    fn update_weights(&mut self, genome_1: &[Node<f32>], genome_2: &[Node<f32>]) {
        let fitter: FnvHashMap<usize, &Node<f32>> = genome_1.iter().map(|n| (n.gin, n)).collect();
        let other: FnvHashMap<usize, &Node<f32>> = genome_2.iter().map(|n| (n.gin, n)).collect();
        for node in &mut self.genome {
            let parent = fitter
                .get(&node.gin)
                .or_else(|| other.get(&node.gin))
                .expect("every gene of a child comes from a parent");
            node.w = parent.w;
        }
    }

    /// Renders this network to a Graphviz DOT file.
    ///
    /// See <https://www.graphviz.org/documentation/>.
    pub fn render_to_dot(
        &self,
        file_path: impl AsRef<Path>,
        graph_name: &str,
        print_jumper: bool,
        print_weight: bool,
    ) -> GenResult<()> {
        let path = file_path.as_ref();
        crate::ensure_parent_dir(path)?;
        let f = File::create(path)?;
        let mut writer = BufWriter::new(f);

        let escaped_name = escape_dot_id(graph_name);
        writeln!(writer, "digraph \"{escaped_name}\" {{")?;

        writer.write_all(
            b"\trankdir=BT;\n\
              \tsplines=spline;\n\
              \tratio=1.0;\n\
              \tremincross=true;\n\
              \tnode [fixedsize=false, remincross=true];\n\n",
        )?;

        // Input cluster.
        writer.write_all(
            b"\tsubgraph cluster_0 {\n\
              \t\tcolor=white;\n\
              \t\tnode [style=bold, color=orchid, shape=doublecircle];\n\
              \t",
        )?;
        for i in 0..self.input_map.len() {
            write!(writer, "I{i} ")?;
        }
        writer.write_all(b";\n\t}\n")?;

        let parsed = self.parse().ok_or_else(|| {
            render_error("cannot render DOT: malformed network genome")
        })?;
        let root_ids: Vec<usize> = parsed
            .iter()
            .filter(|n| n.parent.is_none())
            .map(|n| n.id)
            .collect();

        // Output cluster.
        writer.write_all(
            b"\tsubgraph cluster_1 {\n\
              \t\tcolor=white;\n\
              \t\tnode [style=bold, color=tomato, shape=doublecircle];\n\
              \t",
        )?;
        for &id in &root_ids {
            write!(writer, "N{id} ")?;
        }
        writer.write_all(b";\n\t}\n\n")?;

        if print_jumper {
            // Forward jumpers cluster.
            writer.write_all(
                b"\tsubgraph cluster_2 {\n\
                  \t\tcolor=white;\n\
                  \t\tnode [style=solid, color=cornflowerblue, shape=circle];\n\
                  \t",
            )?;
            let mut empty = true;
            for node in &self.genome {
                if let JumpForward { source_id } = node.allele {
                    empty = false;
                    write!(writer, "JF{source_id} ")?;
                }
            }
            if !empty {
                writer.write_all(b";\n")?;
            }
            writer.write_all(b"\t}\n\n")?;

            // Recurrent jumpers cluster.
            writer.write_all(
                b"\tsubgraph cluster_3 {\n\
                  \t\tcolor=white;\n\
                  \t\tnode [style=solid, color=yellowgreen, shape=circle];\n\
                  \t",
            )?;
            empty = true;
            for node in &self.genome {
                if let JumpRecurrent { source_id } = node.allele {
                    empty = false;
                    write!(writer, "JR{source_id} ")?;
                }
            }
            if !empty {
                writer.write_all(b";\n")?;
            }
            writer.write_all(b"\t}\n\n")?;
        }

        // Align output neurons on the same rank.
        writer.write_all(b"\t{ rank=max; ")?;
        for &id in &root_ids {
            write!(writer, "N{id} ")?;
        }
        writer.write_all(b"};\n")?;

        // Align input nodes on the same rank.
        writer.write_all(b"\t{ rank=min; ")?;
        for i in 0..self.input_map.len() {
            write!(writer, "I{i} ")?;
        }
        writer.write_all(b"};\n")?;

        let mut stack: Vec<(String, String)> = Vec::with_capacity(self.genome.len());
        let label_for = |w: f32| {
            if print_weight {
                format!("[label=\"{w:.3}\"]")
            } else {
                "[label=\"\"]".to_string()
            }
        };

        for node in self.genome.iter().rev() {
            match node.allele {
                Input { label } => {
                    stack.push((format!("I{label}"), label_for(node.w)));
                }
                JumpForward { source_id } => {
                    let src = if print_jumper {
                        format!("JF{source_id}")
                    } else {
                        format!("N{source_id}")
                    };
                    stack.push((src, label_for(node.w)));
                }
                JumpRecurrent { source_id } => {
                    let src = if print_jumper {
                        format!("JR{source_id}")
                    } else {
                        format!("N{source_id}")
                    };
                    stack.push((src, label_for(node.w)));
                }
                Neuron { id } => {
                    let arity = 1 - node.iota;
                    if arity < 0 {
                        return Err(render_error(format!(
                            "malformed genome while rendering DOT: negative arity for neuron N{id}"
                        )));
                    }
                    for _ in 0..(arity as usize) {
                        let (x, label) = stack.pop().ok_or_else(|| {
                            render_error(format!(
                                "malformed genome while rendering DOT: stack underflow at neuron N{id}"
                            ))
                        })?;
                        writeln!(writer, "    {x} -> N{id}{label};")?;
                    }
                    stack.push((format!("N{id}"), label_for(node.w)));
                }
                Bias => {
                    stack.push(("B".to_string(), label_for(node.w)));
                }
            }
        }

        writer.write_all(b"}\n")?;
        writer.flush()?;
        Ok(())
    }

    /// Paper example parent 1 (2 inputs, 1 output).
    #[cfg(test)]
    pub(crate) fn build_from_example() -> Self {
        Network::_build_parent1_from_example()
    }

    #[cfg(test)]
    pub(crate) fn _build_parent1_from_example() -> Self {
        let input_map = vec![1.0_f32, 1.0_f32];
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 0.6, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 0.8, -1, 1),
            Node::new(Neuron { id: 3 }, 7, 0.9, -1, 2),
            Node::new(Input { label: 0 }, 8, 0.1, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Input { label: 1 }, 9, 0.4, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Input { label: 1 }, 3, 0.5, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Neuron { id: 2 }, 4, 0.2, -3, 1),
            Node::new(JumpForward { source_id: 3 }, 13, 0.3, IOTA_INPUT_VALUE, 2),
            Node::new(Input { label: 0 }, 5, 0.7, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Input { label: 1 }, 6, 0.8, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(JumpRecurrent { source_id: 0 }, 12, 0.2, IOTA_INPUT_VALUE, 2),
        ];
        Network {
            genome,
            input_map,
            output_size: 1,
            alpha: DEFAULT_ALPHA,
        }
    }

    #[cfg(test)]
    pub(crate) fn _build_parent2_from_example() -> Self {
        let input_map = vec![1.0_f32, 1.0_f32];
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 0.8, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 1.0, -2, 1),
            Node::new(JumpRecurrent { source_id: 1 }, 10, 0.3, IOTA_INPUT_VALUE, 1),
            Node::new(Input { label: 0 }, 11, 0.1, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Input { label: 1 }, 3, 0.7, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Neuron { id: 2 }, 4, 0.9, -1, 1),
            Node::new(Input { label: 0 }, 5, 0.5, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
            Node::new(Input { label: 1 }, 6, 2.8, IOTA_INPUT_VALUE, INPUT_NODE_DEPTH_VALUE),
        ];
        Network {
            genome,
            input_map,
            output_size: 1,
            alpha: DEFAULT_ALPHA,
        }
    }
}

/// Escapes a DOT quoted identifier so quotes, backslashes, and control characters cannot break
/// syntax.
fn escape_dot_id(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' | '\r' | '\t' => out.push(' '),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cge::genes::{b, i, jf, n};

    #[test]
    fn set_alpha_accepts_zero_and_positive() {
        let mut net = Network::new(2, 1);
        assert_eq!(net.alpha(), DEFAULT_ALPHA);
        net.set_alpha(0.0);
        assert_eq!(net.alpha(), 0.0);
        net.set_alpha(2.5);
        assert_eq!(net.alpha(), 2.5);
    }

    #[test]
    #[should_panic(expected = "alpha must be finite and non-negative")]
    fn set_alpha_rejects_negative() {
        let mut net = Network::new(2, 1);
        net.set_alpha(-0.1);
    }

    #[test]
    #[should_panic(expected = "alpha must be finite and non-negative")]
    fn set_alpha_rejects_nan() {
        let mut net = Network::new(2, 1);
        net.set_alpha(f32::NAN);
    }

    #[test]
    #[should_panic(expected = "alpha must be finite and non-negative")]
    fn set_alpha_rejects_infinity() {
        let mut net = Network::new(2, 1);
        net.set_alpha(f32::INFINITY);
    }

    #[test]
    fn render_to_dot_writes_valid_syntax_and_jf_weight() {
        // N0[N1[I0], JF(1)] with distinct weight 0.375 on JF(1) (source_id = 1).
        let mut jf_node = jf(1, 4, 1);
        jf_node.w = 0.375;
        let net = Network::from_genome(vec![n(0, 1, 2, 0), n(1, 2, 1, 1), i(0, 3), jf_node], 1, 1);

        let path = std::env::temp_dir().join(format!(
            "fluffy_penguin_dot_test_{}.dot",
            std::process::id()
        ));
        net.render_to_dot(&path, "spec \"quoted\"\nname", true, true)
            .expect("render_to_dot succeeds");
        let dot = std::fs::read_to_string(&path).expect("read dot");
        let _ = std::fs::remove_file(&path);

        assert!(
            dot.starts_with("digraph \"spec \\\"quoted\\\" name\" {\n"),
            "unexpected header:\n{dot}"
        );
        assert!(!dot.contains("{{"), "unmatched double brace in DOT:\n{dot}");
        assert!(
            dot.contains("JF1 -> N0[label=\"0.375\"];"),
            "JumpForward edge should print node.w (0.375), not source_id (1):\n{dot}"
        );
    }

    #[test]
    fn deep_chain_crossover_is_iterative_on_small_stack() {
        // Build two compatible chains of depth 2,000, where parent A has a Bias on the deepest
        // neuron and parent B has Input(1) on the deepest neuron. On a 256 KiB stack the old
        // recursive recombination (~0.8 MiB frames in debug) would overflow.
        let depth = 2_000_usize;
        let make_chain = |extra_leaf: Node<f32>| {
            let mut genome = Vec::with_capacity(depth + 3);
            let mut gin = 1_usize;
            for d in 0..depth {
                genome.push(n(d, gin, 1, d as u16));
                gin += 1;
            }
            genome.push(n(depth, gin, 2, depth as u16));
            gin += 1;
            genome.push(i(0, gin));
            genome.push(extra_leaf);
            Network::from_genome(genome, 2, 1)
        };
        let extra_gin_a = depth + 3;
        let extra_gin_b = depth + 4;
        let mut bias_a = b(extra_gin_a);
        bias_a.w = 0.25;
        let mut input_b = i(1, extra_gin_b);
        input_b.w = 0.75;

        let a = make_chain(bias_a);
        let b_net = make_chain(input_b);
        assert!(a.is_valid() && b_net.is_valid());

        let child = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(move || {
                assert!(crate::serialization::parents_compatible_for_crossover(
                    &a, &b_net
                ));
                Network::crossover(&a, &b_net, 1.0, 0.5)
            })
            .expect("spawn small-stack thread")
            .join()
            .expect("iterative crossover should not overflow a 256 KiB stack");

        assert!(child.is_valid());
        assert!(
            child.genome.iter().any(|g| g.gin == extra_gin_a && g.allele == Bias),
            "child must inherit parent A's Bias"
        );
        assert!(
            child
                .genome
                .iter()
                .any(|g| g.gin == extra_gin_b && g.allele == Input { label: 1 }),
            "child must inherit parent B's Input(1)"
        );
    }

    #[test]
    fn evaluate_returns_outputs_in_root_order() {
        // Two distinct roots N0 (weight 0.5, input weight 1.0 -> 1.0 * 0.5 = 0.5)
        // and N1 (weight 0.25, input weight -2.0 -> -2.0 * 0.25 = -0.5) with α = 0 (identity).
        let mut n0 = n(0, 1, 1, 0);
        n0.w = 0.5;
        let mut i0 = i(0, 2);
        i0.w = 1.0;
        let mut n1 = n(1, 3, 1, 0);
        n1.w = 0.25;
        let mut i1 = i(0, 4);
        i1.w = -2.0;

        let mut net = Network::from_genome(vec![n0, i0, n1, i1], 1, 2);
        net.set_alpha(0.0);
        net.update_input(&[1.0]);
        assert_eq!(net.evaluate(), vec![0.5, -0.5]);
    }

    #[test]
    fn deep_nested_forward_jumpers_evaluate_in_linear_time_and_memory() {
        // Build a 1,500-deep chain where every neuron at depth d <= depth - 2 also has a
        // JumpForward to depth d + 2 (overlapping forward jumpers that caused quadratic/OOM queue
        // growth in the old stack-machine scheduler).
        let depth = 1_500_usize;
        let mut genome = Vec::with_capacity(depth * 2 + 2);
        let mut gin = 1_usize;
        for d in 0..depth {
            let has_jf = d + 2 <= depth;
            let arity = if has_jf { 2 } else { 1 };
            let mut neuron = n(d, gin, arity, d as u16);
            neuron.w = 0.5;
            genome.push(neuron);
            gin += 1;
            if has_jf {
                let mut jumper = jf(d + 2, gin, (d + 1) as u16);
                jumper.w = 0.25;
                genome.push(jumper);
                gin += 1;
            }
        }
        let mut leaf_neuron = n(depth, gin, 1, depth as u16);
        leaf_neuron.w = 0.5;
        genome.push(leaf_neuron);
        gin += 1;
        genome.push(i(0, gin));

        let mut net = Network::from_genome(genome, 1, 1);
        assert!(net.is_valid());
        net.update_input(&[1.0]);
        let out = net.evaluate();
        assert_eq!(out.len(), 1);
        assert!(out[0].is_finite());
    }

    #[test]
    fn render_to_dot_uses_parsed_sparse_root_ids() {
        let net = Network::from_genome(vec![n(42, 1, 1, 0), i(0, 2)], 1, 1);
        let path = std::env::temp_dir().join(format!(
            "fluffy_penguin_sparse_root_{}.dot",
            std::process::id()
        ));
        net.render_to_dot(&path, "sparse", false, false).unwrap();
        let dot = std::fs::read_to_string(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert!(dot.contains("N42 "), "expected root N42 in DOT:\n{dot}");
        assert!(
            dot.contains("{ rank=max; N42 };"),
            "expected rank=max for N42:\n{dot}"
        );
        assert!(!dot.contains("N0 "), "must not invent phantom N0:\n{dot}");
    }

    #[test]
    fn fresh_neurons_report_their_input_count() {
        let net = Network::new(11, 3);
        let neurons: Vec<_> = net.genome().iter().filter(|n| n.is_neuron()).collect();
        assert_eq!(neurons.len(), 3);
        for node in net.genome() {
            let expected = node.is_neuron().then_some(11);
            assert_eq!(node.input_count(), expected);
        }
    }

    #[test]
    fn input_count_follows_the_genome() {
        let net = Network::build_from_example();
        let counts: Vec<(usize, Option<usize>)> = net
            .genome()
            .iter()
            .filter(|n| n.is_neuron())
            .map(|n| (n.gin(), n.input_count()))
            .collect();
        assert_eq!(counts, [(1, Some(2)), (2, Some(2)), (7, Some(2)), (4, Some(4))]);
    }

    #[test]
    fn value_is_a_neurons_last_output() {
        let mut net = Network::build_from_example();
        for node in net.genome() {
            assert_eq!(node.value(), node.is_neuron().then_some(0.0));
        }
        net.update_input(&[0.5, -1.5]);
        let outputs = net.evaluate();
        let roots: Vec<f32> = net
            .genome()
            .iter()
            .take(1)
            .map(|n| n.value().unwrap() * n.weight())
            .collect();
        assert_eq!(roots, outputs);
        for node in net.genome() {
            match node.value() {
                Some(v) => assert!(node.is_neuron() && v.is_finite()),
                None => assert!(!node.is_neuron()),
            }
        }

        let mut fresh = Network::new(4, 3);
        fresh.update_input(&[0.5, -1.0, 2.0, 0.25]);
        let outputs = fresh.evaluate();
        let roots: Vec<f32> = fresh
            .genome()
            .iter()
            .filter(|n| n.is_neuron())
            .map(|n| n.value().unwrap() * n.weight())
            .collect();
        assert_eq!(roots, outputs);
    }

    #[test]
    fn input_is_the_stored_input_vector() {
        let mut net = Network::new(4, 2);
        assert_eq!(net.input(), [0.0; 4]);
        let x = [0.5, -1.0, 2.0, 0.25];
        net.update_input(&x);
        assert_eq!(net.input(), x);
        net.evaluate();
        assert_eq!(net.input(), x);
        net.reset_state();
        assert_eq!(net.input(), x);
        for node in net.genome().iter().filter(|n| n.is_neuron()) {
            assert_eq!(node.value(), Some(0.0));
        }
    }
}
