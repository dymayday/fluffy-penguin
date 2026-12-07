//! This is the core of our A.I. engine. "EANT2 with prune" is the algorithm we choose to implement and some
//! documentation can be found in this repository.
//! We choose EANT2 because of its capability to evolve its own structure and prune the connections
//! that are unnecessary. I find it very cool and powerful and I invit you to learn more about this
//! beautiful peace of art =].

extern crate futures;
extern crate rand;
extern crate rayon;
extern crate serde;
extern crate tokio_threadpool;
#[macro_use]
extern crate serde_derive;
extern crate bincode;
extern crate fnv;

pub mod activation;
pub mod cge;
pub mod error;
pub mod genetic_algorithm;
pub mod utils;


#[cfg(test)]
mod activation_tests {
    use crate::activation;

    #[test]
    fn activation_test_relu() {
        assert_eq!(0.570_342_3f32, activation::relu(0.570_342_3f32));
        assert_eq!(0.0f32, activation::relu(-10.570_342f32));
    }


    #[test]
    fn activation_test_sigmoids() {
        assert_eq!(0.731_058_6f32, activation::sigmoids(1.0f32));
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
            // α = 0 is the identity.
            (1e25, 0.0, 1e25),
            (-1e25, 0.0, -1e25),
            // α·x² ≈ 1: 1e20 / √2.
            (1e20, 1e-40, 7.071_068e19),
        ] {
            let got = activation::isru(x, alpha);
            assert!(close(got, want), "isru({}, {}) = {}, want {}", x, alpha, got, want);
        }
        // α = ±0 is the identity, infinities included.
        for &alpha in &[0.0_f32, -0.0] {
            assert_eq!(activation::isru(f32::INFINITY, alpha), f32::INFINITY);
            assert_eq!(activation::isru(f32::NEG_INFINITY, alpha), f32::NEG_INFINITY);
        }
        // ISRLU shares ISRU's negative branch.
        assert!(close(activation::isrlu(-1e25, 1.0), -1.0));
    }
}


#[cfg(test)]
mod specimen {
    use crate::genetic_algorithm::individual::Specimen;

    #[test]
    fn structural_mutation() {
        let mut specimen_origin: Specimen<f32> = Specimen::new_from_example();
        let mut specimen_mutated: Specimen<f32> = specimen_origin.clone();
        let input_vector: Vec<f32> = vec![1_f32; 2];

        specimen_origin.update_input(&input_vector);
        let specimen_origin_output: Vec<f32> = specimen_origin.evaluate();

        specimen_mutated.update_input(&input_vector);

        // Get a not accurate but valid GIN value from the size of the Specimen's genome.
        let mut gin: usize = specimen_origin.ann.genome.len() * 2;
        let mut nn_id: usize = specimen_origin.ann.genome.len();
        for _ in 0..30 {
            let (gin_tmp, nn_id_tmp) = specimen_mutated
                .structural_mutation(0.5, gin, nn_id)
                .unwrap_or((gin, nn_id));
            gin = gin_tmp;
            nn_id = nn_id_tmp;
            specimen_mutated.update_input(&input_vector);
            let nodes_str: Vec<String> = specimen_mutated
                .ann
                .genome
                .iter()
                .map(|n| format!("{}{:^2}", &n, &n.iota))
                .collect();
            println!("{}", nodes_str.join(" "));
            let iota_sum: i32 = specimen_mutated.ann.genome.iter().map(|n| n.iota).sum();
            println!("{}", iota_sum);

            assert_eq!(
                specimen_origin_output.len(),
                specimen_mutated.evaluate().len()
            );
        }
    }
}


#[cfg(test)]
mod network {
    use crate::cge::Network;
    use crate::cge::{Allele::*, Node};
    use fnv::FnvHashMap;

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
            neuron_map: vec![],
            neuron_indices_map: FnvHashMap::default(),
            output_size: 1,
            alpha: 0.0,
        };
        assert_eq!(net.evaluate(), Some(vec![1.25]));
        assert_eq!(format!("{}", net.genome[2]).trim(), "B");
    }

    #[test]
    fn neuron_map_does_not_grow_with_neuron_ids() {
        let genome = vec![
            Node::new(Neuron { id: 1_000_000 }, 1, 1.0, 0, 0),
            Node::new(Input { label: 0 }, 2, 1.0, 1, 999),
        ];
        let mut net = Network {
            genome,
            input_map: vec![1.0],
            neuron_map: vec![],
            neuron_indices_map: FnvHashMap::default(),
            output_size: 1,
            alpha: 1.0,
        };
        net.update();
        assert!(net.neuron_map.len() <= 1);
    }

    #[test]
    fn reset_state_zeroes_neuron_values() {
        let mut net = Network::build_from_example();
        net.evaluate();
        assert!(net.genome.iter().any(|n| n.is_neuron() && n.value != 0.0));
        net.reset_state();
        assert!(net.genome.iter().filter(|n| n.is_neuron()).all(|n| n.value == 0.0));
    }

    #[test]
    fn new_genes_get_a_usable_step_size() {
        assert_eq!(Node::new(Input { label: 0 }, 1, 0.0, 1, 999).sigma, 0.1);
    }

    #[test]
    fn evaluation_ann_from_example() {
        let mut network = Network::build_from_example();
        // The paper's example uses an identity transfer function: ISRU with α = 0 is the identity.
        network.set_alpha(0.0);
        // test first pass
        assert_eq!(network.evaluate(), Some(vec![0.654_000_04f32]));
        // test second pass
        assert_eq!(network.evaluate(), Some(vec![0.680_160_05f32]));
    }

    #[test]
    /// This tests the evaluation of a network which contains
    /// A JF node right after the its source Neuron.
    fn evaluation_jump_forward_after_neuron() {
        let genome: Vec<Node<f32>> = vec![
            Node {
                allele: Neuron { id: 0 },
                gin: 1,
                w: 0.6,
                sigma: 0.01,
                iota: -2,
                value: 0.0,
                depth: 0,
            },
            Node {
                allele: JumpRecurrent { source_id: 2 },
                gin: 23,
                w: 0.0,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 1,
            },
            Node {
                allele: Neuron { id: 1 },
                gin: 2,
                w: 0.8,
                sigma: 0.01,
                iota: -2,
                value: 0.0,
                depth: 1,
            },
            Node {
                allele: JumpForward { source_id: 3 },
                gin: 24,
                w: 0.0,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 2,
            },
            Node {
                allele: Neuron { id: 3 },
                gin: 3,
                w: 0.9,
                sigma: 0.01,
                iota: 0,
                value: 0.0,
                depth: 2,
            },
            Node {
                allele: Input { label: 1 },
                gin: 5,
                w: 0.4,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 999,
            },
            Node {
                allele: Input { label: 1 },
                gin: 6,
                w: 0.5,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 999,
            },
            Node {
                allele: Neuron { id: 2 },
                gin: 7,
                w: 0.2,
                sigma: 0.01,
                iota: -3,
                value: 0.0,
                depth: 1,
            },
            Node {
                allele: JumpForward { source_id: 3 },
                gin: 8,
                w: 0.3,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 2,
            },
            Node {
                allele: Input { label: 0 },
                gin: 9,
                w: 0.7,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 999,
            },
            Node {
                allele: Input { label: 1 },
                gin: 10,
                w: 0.8,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 999,
            },
            Node {
                allele: JumpRecurrent { source_id: 0 },
                gin: 11,
                w: 0.2,
                sigma: 0.01,
                iota: 1,
                value: 0.0,
                depth: 2,
            },
        ];

        let mut net = Network {
            genome: genome,
            input_map: vec![1., 1.],
            neuron_map: vec![0., 0., 0., 0.],
            neuron_indices_map: FnvHashMap::default(),
            output_size: 1,
            alpha: 1.0,
        };
        let output = net.evaluate().unwrap();
        assert_eq!(output.len(), 1)
    }

    #[test]
    /// A JumpForward must carry its source neuron's output activated once, like a direct
    /// connection.
    fn evaluation_jump_forward_negative_activates_once() {
        use crate::activation::TransferFunctionTrait;
        // N0[ N1[ I0 ], JF1 ]: N1 reaches N0 both directly and through JF1.
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 1.0, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 1.0, 0, 1),
            Node::new(Input { label: 0 }, 3, -2.0, 1, 999),
            Node::new(JumpForward { source_id: 1 }, 4, 1.0, 1, 1),
        ];
        let mut net = Network {
            genome,
            input_map: vec![1.],
            neuron_map: vec![0., 0.],
            neuron_indices_map: FnvHashMap::default(),
            output_size: 1,
            alpha: 1.0,
        };
        let n1 = (-2.0_f32).isru(1.0);
        assert_eq!(net.evaluate(), Some(vec![(n1 + n1).isru(1.0)]));
    }

    #[test]
    /// Neuron outputs must stay bounded, otherwise weighted paths compound until f32 overflows.
    /// N0[ I0, JR0 ] with every weight at the parametric-mutation cap (10) is a positive
    /// self-loop with a gain of 10 per evaluation. 1e25 also makes the neuron's sum overflow `x * x`.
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
                neuron_map: vec![0.],
                neuron_indices_map: FnvHashMap::default(),
                output_size: 1,
                alpha: 1.0,
            };
            for step in 0..100 {
                let out = net.evaluate().unwrap()[0];
                // Saturated neuron (~1) times its weight (10).
                assert!(out > 9.9 && out <= 10.0, "input {} step {}: out = {}", input, step, out);
            }
        }
    }

    #[test]
    /// A JumpRecurrent must read its source's previous output o(t-1) (CGE paper, Eq. 5), even
    /// when the source neuron is evaluated earlier in the same pass (it sits to the right).
    fn evaluation_jump_recurrent_reads_previous_step() {
        // N0[ N1[ JR2 ], N2[ I0 ] ], α = 0 (identity activation), all weights 1.
        let genome: Vec<Node<f32>> = vec![
            Node::new(Neuron { id: 0 }, 1, 1.0, -1, 0),
            Node::new(Neuron { id: 1 }, 2, 1.0, 0, 1),
            Node::new(JumpRecurrent { source_id: 2 }, 3, 1.0, 1, 2),
            Node::new(Neuron { id: 2 }, 4, 1.0, 0, 1),
            Node::new(Input { label: 0 }, 5, 1.0, 1, 999),
        ];
        let mut net = Network {
            genome,
            input_map: vec![1.],
            neuron_map: vec![0., 0., 0.],
            neuron_indices_map: FnvHashMap::default(),
            output_size: 1,
            alpha: 0.0,
        };
        // Pass 1: N2 = 1, but JR2 still carries N2's previous output (0): 0 + 1.
        assert_eq!(net.evaluate(), Some(vec![1.0]));
        // Pass 2: N2 = 0, JR2 carries N2's pass-1 output (1): 1 + 0.
        net.update_input(&[0.0]);
        assert_eq!(net.evaluate(), Some(vec![1.0]));
    }
}


#[cfg(test)]
mod node_tests {
    use crate::cge::{Allele, Node};

    #[test]
    fn neuron() {
        Node::new(Allele::Neuron { id: 0 }, 0_usize, 0.3_f32, 1_i32, 0);
    }

    #[test]
    fn input() {
        Node::new(Allele::Input { label: 0 }, 0_usize, 0.3_f32, 1_i32, 99);
    }

    #[test]
    fn forward_jumper_connection() {
        Node::new(
            Allele::JumpForward { source_id: 0 },
            0_usize,
            0.3_f32,
            1_i32,
            1,
        );
    }

    #[test]
    fn recurrent_jumper_connection() {
        Node::new(
            Allele::JumpRecurrent { source_id: 0 },
            0_usize,
            0.3_f32,
            1_i32,
            1,
        );
    }

    #[test]
    fn not_a_node() {
        Node::new_nan(0 as usize, 1);
    }
}
