//! Linear genome genes ([`Node`]) and their forms ([`Allele`]).

use rand::{Rng, RngExt};
use std::fmt;

/// Iota value of a leaf gene (input, jumper, or bias), used to verify sub-genome completeness.
pub(crate) const IOTA_INPUT_VALUE: i32 = 1;
/// Sentinel depth value for leaf input and bias genes.
pub(crate) const INPUT_NODE_DEPTH_VALUE: u16 = 999;
/// Initial CMA-ES step size per weight (EANT2 2008, §4.2).
pub(crate) const NEW_GENE_SIGMA: f32 = 0.1;

/// The form taken by a gene in a CGE linear genome.
///
/// A gene can be a neuron, a network input, a forward or recurrent jumper connecting two neurons,
/// or a constant bias.
///
/// This enum is marked `#[non_exhaustive]` because new gene types may be added in future minor
/// releases.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Allele {
    /// A neuron vertex, the basic processing unit of an artificial neural network.
    Neuron { id: usize },
    /// A network input gene referencing the sensory signal at index `label`.
    Input { label: usize },
    /// A forward jumper connection starting from a neuron at a strictly higher depth (`source_id`)
    /// and ending at a neuron at a lower depth.
    JumpForward { source_id: usize },
    /// A recurrent jumper connection reading the previous-step output `o(t - 1)` of `source_id`.
    JumpRecurrent { source_id: usize },
    /// A constant input of `1.0` to its parent neuron, contributing its weight as a bias term.
    Bias,
}

/// What a direct input of a Neuron reads from. Two inputs of one Neuron with the same source are
/// the same edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Source {
    Input(usize),
    Forward(usize),
    Recurrent(usize),
    Bias,
    Neuron(usize),
}

impl Allele {
    /// The source key of this gene.
    pub(crate) fn source(self) -> Source {
        match self {
            Allele::Input { label } => Source::Input(label),
            Allele::JumpForward { source_id } => Source::Forward(source_id),
            Allele::JumpRecurrent { source_id } => Source::Recurrent(source_id),
            Allele::Bias => Source::Bias,
            Allele::Neuron { id } => Source::Neuron(id),
        }
    }
}

/// A single gene in a CGE linear genome.
///
/// Fields are crate-private to preserve structural invariants; use [`Node::allele`], [`Node::gin`],
/// [`Node::weight`], and [`Node::is_neuron`] to inspect a network's genome.
#[derive(Clone, Debug, PartialEq)]
pub struct Node<T> {
    /// The specific form this gene takes.
    pub(crate) allele: Allele,
    /// Global Innovation Number recording when this gene was introduced.
    pub(crate) gin: usize,
    /// Synaptic weight of the connection encoded by this gene.
    pub(crate) w: T,
    /// `1 - n`, where `n` is the number of direct inputs of a neuron (`1` for leaf genes).
    pub(crate) iota: i32,
    /// Cached previous output value of a neuron, used by recurrent connections at the next step.
    pub(crate) value: T,
    /// Depth of the gene in the genome tree (`INPUT_NODE_DEPTH_VALUE` for input/bias genes).
    pub(crate) depth: u16,
}

impl<T> Node<T> {
    /// Returns the [`Allele`] of this gene.
    pub fn allele(&self) -> Allele {
        self.allele
    }

    /// Returns the Global Innovation Number (GIN) of this gene.
    pub fn gin(&self) -> usize {
        self.gin
    }

    /// Returns whether this gene is a [`Allele::Neuron`].
    pub fn is_neuron(&self) -> bool {
        matches!(self.allele, Allele::Neuron { .. })
    }
}

impl<T> Node<T> {
    /// For a [`Allele::Neuron`], returns how many direct inputs it has; `None` for every other gene.
    ///
    /// ```
    /// use fluffy_penguin::cge::Network;
    ///
    /// let net = Network::new(3, 1);
    /// assert_eq!(net.genome()[0].input_count(), Some(3));
    /// assert_eq!(net.genome()[1].input_count(), None);
    /// ```
    pub fn input_count(&self) -> Option<usize> {
        self.is_neuron().then(|| (1 - self.iota) as usize)
    }
}

impl<T: Copy> Node<T> {
    /// Returns the synaptic weight of this gene.
    pub fn weight(&self) -> T {
        self.w
    }

    /// For a [`Allele::Neuron`], returns its output from the network's last evaluation (`0` before
    /// the first and after [`reset_state`](crate::cge::Network::reset_state)); `None` for every other
    /// gene.
    ///
    /// ```
    /// use fluffy_penguin::cge::Network;
    ///
    /// let mut net = Network::new(2, 1);
    /// assert_eq!(net.genome()[0].value(), Some(0.0));
    /// assert_eq!(net.genome()[1].value(), None);
    /// net.update_input(&[0.5, -0.25]);
    /// let output = net.evaluate()[0];
    /// let root = &net.genome()[0];
    /// assert_eq!(root.value().unwrap() * root.weight(), output);
    /// ```
    pub fn value(&self) -> Option<T> {
        self.is_neuron().then_some(self.value)
    }
}

impl Node<f32> {
    pub(crate) fn new(allele: Allele, gin: usize, w: f32, iota: i32, depth: u16) -> Self {
        Node {
            allele,
            gin,
            w,
            iota,
            value: 0.0_f32,
            depth,
        }
    }

    /// Returns a random weight in `[-1.0, 1.0]` with 3 decimal digits, drawn from `rng`.
    pub(crate) fn random_weight_with<R: Rng>(rng: &mut R) -> f32 {
        rng.random_range(-1000_i32..1001_i32) as f32 / 1000.0
    }
}

impl fmt::Display for Node<f32> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self.allele {
            Allele::Input { label } => format!("I{label:<3}"),
            Allele::Neuron { id } => format!("N{id:<3}"),
            Allele::JumpForward { source_id } => format!("JF{source_id:<3}"),
            Allele::JumpRecurrent { source_id } => format!("JR{source_id:<3}"),
            Allele::Bias => "B".to_string(),
        };
        write!(f, "{msg:^3}")
    }
}
