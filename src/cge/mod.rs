//! Common Genetic Encoding (CGE) linear genome representation for artificial neural networks.
//!
//! In CGE, a genotype is a sequence of genes ([`Node`]) whose order implicitly represents the
//! topology of a network ([`Network`]). Each gene has an [`Allele`]: a neuron vertex, a sensory
//! input, a forward or recurrent jumper connection between neurons, or a constant bias.

mod network;
mod node;
mod structure;

pub use self::network::Network;
pub use self::node::{Allele, Node};

pub(crate) use self::node::NEW_GENE_SIGMA;
#[cfg(test)]
pub(crate) use self::node::Source;
#[cfg(test)]
pub(crate) use self::structure::genes;
pub(crate) use self::structure::TopologyKey;
