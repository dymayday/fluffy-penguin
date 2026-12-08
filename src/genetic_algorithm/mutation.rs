//! The structural mutations of EANT2.

/// The five structural operators of EANT2 (Siebel, Bötel and Sommer 2009).
#[derive(Clone, Copy, Debug)]
pub(crate) enum StructuralMutation {
    /// Add a new hidden Neuron connected to about half of the inputs.
    AddSubNetwork,
    /// Remove a hidden Neuron's sub-genome, and the jumpers sourced from it.
    RemoveSubNetwork,
    /// Add an Input, forward or recurrent connection to a Neuron.
    AddConnection,
    /// Remove a non-Neuron input from a Neuron that has at least 2 inputs.
    RemoveConnection,
    /// Add a Bias to a Neuron that has none.
    AddBias,
}
