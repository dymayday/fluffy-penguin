//! Rust implementation of **EANT2** (*Evolutionary Acquisition of Neural Topologies*) with
//! **CMA-ES** weight tuning and covariance-based pruning (Siebel, Bötel & Sommer, 2009).
//!
//! # Quick Start
//!
//! ```
//! use fluffy_penguin::genetic_algorithm::Population;
//!
//! let mut population = Population::with_seed(4, 2, 1, 42);
//! population.set_max_tuning_steps(3);
//!
//! while !population.is_tuned() {
//!     population.exploitation();
//!     for specimen in population.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
//!         specimen.update_input(&[0.5, -0.5]);
//!         let out = specimen.evaluate()[0];
//!         specimen.fitness = -(out - 0.25).powi(2);
//!     }
//! }
//! population.evolve();
//! assert_eq!(population.generation(), 1);
//! ```

pub mod activation;
pub mod cge;
pub mod error;
pub mod genetic_algorithm;
mod serialization;

use std::io;
use std::path::Path;

/// Creates any missing parent directories for `path`, safely ignoring bare file names and root
/// paths.
pub(crate) fn ensure_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

#[cfg(test)]
mod activation_tests {
    use crate::activation;

    #[test]
    fn activation_test_relu() {
        assert_eq!(0.570_342_3_f32, activation::relu(0.570_342_3_f32));
        assert_eq!(0.0_f32, activation::relu(-10.570_342_f32));
    }

    #[test]
    fn activation_test_sigmoid() {
        assert_eq!(0.731_058_6_f32, activation::sigmoid(1.0_f32));
    }

    #[test]
    /// ISRU saturates at ±1/√α on both sides, with no 0/NaN from `α·x²` overflowing.
    fn activation_test_isru() {
        let close = |got: f32, want: f32| (got - want).abs() <= want.abs() * 1e-5;
        for &(x, alpha, want) in &[
            (1e25_f32, 1.0_f32, 1.0_f32),
            (-1e25, 1.0, -1.0),
            (f32::INFINITY, 1.0, 1.0),
            (f32::NEG_INFINITY, 1.0, -1.0),
            (1e25, 4.0, 0.5),
            (-1e25, 4.0, -0.5),
            (1e25, 0.0, 1e25),
            (-1e25, 0.0, -1e25),
            (1e20, 1e-40, 7.071_068e19),
        ] {
            let got = activation::isru(x, alpha);
            assert!(
                close(got, want),
                "isru({x}, {alpha}) = {got}, want {want}"
            );
        }
        for &alpha in &[0.0_f32, -0.0] {
            assert_eq!(activation::isru(f32::INFINITY, alpha), f32::INFINITY);
            assert_eq!(
                activation::isru(f32::NEG_INFINITY, alpha),
                f32::NEG_INFINITY
            );
        }
        assert!(close(activation::isrlu(-1e25, 1.0), -1.0));
    }
}

#[cfg(test)]
mod specimen {
    use crate::genetic_algorithm::Specimen;

    #[test]
    fn structural_mutation() {
        let mut specimen_origin: Specimen<f32> = Specimen::new_from_example();
        let mut specimen_mutated: Specimen<f32> = specimen_origin.clone();
        let input_vector = [1.0_f32; 2];

        specimen_origin.update_input(&input_vector);
        let specimen_origin_output: Vec<f32> = specimen_origin.evaluate();

        specimen_mutated.update_input(&input_vector);

        let mut gin: usize = specimen_origin.ann.genome.len() * 2;
        let mut nn_id: usize = specimen_origin.ann.genome.len();
        for _ in 0..30 {
            let (gin_tmp, nn_id_tmp) = specimen_mutated.structural_mutation(gin, nn_id);
            gin = gin_tmp;
            nn_id = nn_id_tmp;
            specimen_mutated.update_input(&input_vector);
            assert_eq!(
                specimen_origin_output.len(),
                specimen_mutated.evaluate().len()
            );
        }
    }
}

#[cfg(test)]
mod network {
    use crate::activation;
    use crate::cge::{Allele::*, Network, Node};

    #[test]
    fn bias_evaluates_to_its_weight() {
        // N0[ I0, B ], α = 0, input 2: 2*0.5 + 0.25
        let genome = vec![
            Node::new(Neuron { id: 0 }, 1, 1.0, -1, 0),
            Node::new(Input { label: 0 }, 2, 0.5, 1, 999),
            Node::new(Bias, 3, 0.25, 1, 999),
        ];
        let mut net = Network {
            genome,
            input_map: vec![2.0],
            output_size: 1,
            alpha: 0.0,
        };
        assert_eq!(net.evaluate(), vec![1.25]);
        assert_eq!(format!("{}", net.genome[2]).trim(), "B");
    }

    #[test]
    fn reset_state_zeroes_neuron_values() {
        let mut net = Network::build_from_example();
        net.evaluate();
        assert!(net.genome.iter().any(|n| n.is_neuron() && n.value != 0.0));
        net.reset_state();
        assert!(
            net.genome
                .iter()
                .filter(|n| n.is_neuron())
                .all(|n| n.value == 0.0)
        );
    }

    #[test]
    fn evaluation_ann_from_example() {
        let mut network = Network::build_from_example();
        network.set_alpha(0.0);
        assert_eq!(network.evaluate(), vec![0.654_000_04_f32]);
        assert_eq!(network.evaluate(), vec![0.680_160_05_f32]);
    }

    #[test]
    fn evaluation_jump_forward_after_neuron() {
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 0.6, -2, 0),
            Node::new(JumpRecurrent { source_id: 2 }, 23, 0.0, 1, 1),
            Node::new(Neuron { id: 1 }, 2, 0.8, -2, 1),
            Node::new(JumpForward { source_id: 3 }, 24, 0.0, 1, 2),
            Node::new(Neuron { id: 3 }, 3, 0.9, 0, 2),
            Node::new(Input { label: 1 }, 5, 0.4, 1, 999),
            Node::new(Input { label: 1 }, 6, 0.5, 1, 999),
            Node::new(Neuron { id: 2 }, 7, 0.2, -3, 1),
            Node::new(JumpForward { source_id: 3 }, 8, 0.3, 1, 2),
            Node::new(Input { label: 0 }, 9, 0.7, 1, 999),
            Node::new(Input { label: 1 }, 10, 0.8, 1, 999),
            Node::new(JumpRecurrent { source_id: 0 }, 11, 0.2, 1, 2),
        ];

        let mut net = Network {
            genome,
            input_map: vec![1.0, 1.0],
            output_size: 1,
            alpha: 1.0,
        };
        let output = net.evaluate();
        assert_eq!(output.len(), 1);
    }

    #[test]
    fn evaluation_jump_forward_negative_activates_once() {
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 1.0, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 1.0, 0, 1),
            Node::new(Input { label: 0 }, 3, -2.0, 1, 999),
            Node::new(JumpForward { source_id: 1 }, 4, 1.0, 1, 1),
        ];
        let mut net = Network {
            genome,
            input_map: vec![1.0],
            output_size: 1,
            alpha: 1.0,
        };
        let n1 = activation::isru(-2.0_f32, 1.0);
        assert_eq!(net.evaluate(), vec![activation::isru(n1 + n1, 1.0)]);
    }

    #[test]
    fn evaluation_stays_bounded_with_positive_feedback() {
        for &input in &[1.0_f32, 1e25] {
            let genome: Vec<Node<f32>> = vec![
                Node::new(Neuron { id: 0 }, 1, 10.0, -1, 0),
                Node::new(Input { label: 0 }, 2, 10.0, 1, 999),
                Node::new(JumpRecurrent { source_id: 0 }, 3, 10.0, 1, 1),
            ];
            let mut net = Network {
                genome,
                input_map: vec![input],
                output_size: 1,
                alpha: 1.0,
            };
            for step in 0..100 {
                let out = net.evaluate()[0];
                assert!(
                    out > 9.9 && out <= 10.0,
                    "input {input} step {step}: out = {out}"
                );
            }
        }
    }

    #[test]
    fn evaluation_jump_recurrent_reads_previous_step() {
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 1.0, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 1.0, 0, 1),
            Node::new(JumpRecurrent { source_id: 2 }, 3, 1.0, 1, 2),
            Node::new(Neuron { id: 2 }, 4, 1.0, 0, 1),
            Node::new(Input { label: 0 }, 5, 1.0, 1, 999),
        ];
        let mut net = Network {
            genome,
            input_map: vec![1.0],
            output_size: 1,
            alpha: 0.0,
        };
        assert_eq!(net.evaluate(), vec![1.0]);
        net.update_input(&[0.0]);
        assert_eq!(net.evaluate(), vec![1.0]);
    }
}

#[cfg(test)]
mod node_tests {
    use crate::cge::{Allele, Node};

    #[test]
    fn node_accessors() {
        let neuron = Node::new(Allele::Neuron { id: 0 }, 1, 0.3_f32, 1, 0);
        assert!(neuron.is_neuron());
        assert_eq!(neuron.allele(), Allele::Neuron { id: 0 });
        assert_eq!(neuron.gin(), 1);
        assert_eq!(neuron.weight(), 0.3_f32);

        let input = Node::new(Allele::Input { label: 0 }, 2, 0.4_f32, 1, 99);
        assert!(!input.is_neuron());

        let jf = Node::new(Allele::JumpForward { source_id: 0 }, 3, 0.5_f32, 1, 1);
        assert!(!jf.is_neuron());

        let jr = Node::new(Allele::JumpRecurrent { source_id: 0 }, 4, 0.6_f32, 1, 1);
        assert!(!jr.is_neuron());
    }
}
