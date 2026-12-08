//! This example will actually be used during the dev process.

use fluffy_penguin::cge::{Allele, Network, Node};
use fluffy_penguin::genetic_algorithm::{Population, Specimen};
use rand::RngExt;

/// Prints a genome as three aligned rows: node kinds, global innovation numbers, and weights.
fn pretty_print(genome: &[Node<f32>]) {
    let kinds: String = genome.iter().map(|n| format!("{n:^9}")).collect();
    let gins: String = genome.iter().map(|n| format!("{:^9}", n.gin())).collect();
    let weights: String = genome.iter().map(|n| format!("{:^9.3}", n.weight())).collect();
    println!("{kinds}\n{gins}\n{weights}");
}

/// Dev purpose: evaluates a fresh network on a random input vector.
fn _dev_network() {
    let input: Vec<f32> = (0..16)
        .map(|_| rand::rng().random_range(-999_f32..100_f32))
        .collect();
    println!("Random input vector = {input:?}");
    let mut net: Network<f32> = Network::new(input.len(), 9);
    net.update_input(&input);
    println!("Evaluated network output = {:?}", net.evaluate());
    println!();
}

/// Runs a few structure generations on a constant input, printing every specimen's genome.
fn _dev_population(pretty: bool, visualize: bool, print_jumper: bool, print_weights: bool) {
    println!("@_dev_population:");

    let input_vector = [1.0_f32; 2];
    let mut pop: Population<f32> = Population::new(10, 2, 1);

    for _ in 0..30 {
        let generation = pop.generation();
        for (i, specimen) in pop.species_mut().iter_mut().enumerate() {
            println!("Gen{generation:03}: specimen{i:02}");
            if pretty {
                pretty_print(specimen.ann().genome());
            }
            specimen.update_input(&input_vector);
            let output = specimen.evaluate();
            println!("Out: {output:?}\n");
            // evolve() only ranks scored specimens.
            specimen.fitness = output[0];
        }

        if visualize {
            pop.render("examples/", print_jumper, print_weights)
                .expect("Fail to render the population");
        }

        // Tune every specimen's weights until each one stops, scoring only those still tuning.
        while !pop.is_tuned() {
            pop.exploitation();
            for specimen in pop.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
                specimen.update_input(&input_vector);
                specimen.fitness = specimen.evaluate()[0];
            }
        }

        evolve_or_exit(&mut pop);
    }
}

/// Lists the neuron ids of every offspring across a few `evolve()` calls with constant scores.
fn _test_population_crossover(pretty: bool) {
    // With 2 specimens, evolve() keeps a single seed and crossover never runs.
    let mut population: Population<f32> = Population::new(4, 2, 1);

    for evolution in 1..=20 {
        // evolve() only ranks scored specimens.
        for specimen in population.species_mut() {
            specimen.fitness = 0.0;
        }
        population.evolve();

        println!("\n\t///  Evolution {evolution}  \\\\\\");
        for (i, offspring) in population.species().iter().enumerate() {
            let mut neuron_ids: Vec<usize> = offspring
                .ann()
                .genome()
                .iter()
                .filter_map(|n| match n.allele() {
                    Allele::Neuron { id } => Some(id),
                    _ => None,
                })
                .collect();
            neuron_ids.sort_unstable();
            println!("Offspring {i}: neuron ids = {neuron_ids:?}");
            if pretty {
                pretty_print(offspring.ann().genome());
            }
        }
    }
}

/// Runs a few generations with random scores and renders the population after each one.
fn test_population_selection(pretty: bool, print_jumper: bool, print_weights: bool) {
    // The scores are random, so no stopping rule would fire for hundreds of steps on these
    // 81-weight networks: a small tuning cap keeps generations short.
    let generations: usize = 8;
    let mut population: Population<f32> = Population::new(8, 8, 9);
    population.set_max_tuning_steps(20);

    let mut loop_counter: usize = 0;
    while population.generation() < generations {
        loop_counter += 1;
        println!("Loop counter = {loop_counter:>6}");

        if pretty {
            for (i, specimen) in population.species().iter().enumerate() {
                println!("Specimen {i}");
                pretty_print(specimen.ann().genome());
            }
        }

        population.exploitation();
        // Score every specimen still tuning (exploitation() leaves its fitness NaN).
        for specimen in population.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
            specimen.fitness = rand::rng().random_range(0_i32..101_i32) as f32;
        }
        if population.is_tuned() {
            evolve_or_exit(&mut population);
            population
                .render("tmp/", print_jumper, print_weights)
                .expect("Fail to render the population");
        }
    }
}

/// Takes the structure step, exiting if no specimen has a real score to rank by.
fn evolve_or_exit(population: &mut Population<f32>) {
    let before = population.generation();
    population.evolve();
    if population.generation() == before {
        eprintln!("evolve() can't advance: no specimen has a real (non-NaN) score");
        std::process::exit(1);
    }
}

/// Renders a single fresh specimen.
fn _render_specimen(print_jumper: bool, print_weights: bool) {
    let specimen: Specimen<f32> = Specimen::new(2, 1);
    specimen
        .render("examples/origin.dot", "origin", print_jumper, print_weights)
        .expect("Fail to render the specimen");
}

fn main() {
    let (pretty, print_jumper, print_weights) = (false, false, false);
    test_population_selection(pretty, print_jumper, print_weights);
}
