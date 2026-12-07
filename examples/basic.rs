extern crate fluffy_penguin;
extern crate rayon;
use fluffy_penguin::genetic_algorithm::individual::Specimen;
use fluffy_penguin::genetic_algorithm::Population;
use rayon::prelude::*;

fn init_population(population_size: usize, input_size: usize, output_size: usize) -> Population<f32> {
    Population::new(population_size, input_size, output_size)
}

/// returns the indices of the `n` minimum values
fn _n_argmin(data: &Vec<f32>, n: usize) -> Vec<usize> {
    assert!(n <= data.len());
    use std::f32;
    let mut indices: Vec<usize> = Vec::with_capacity(n);
    let mut last_min = f32::NEG_INFINITY;
    for _ in 0..n {
        let (idx, value) =
            data.iter()
                .enumerate()
                .fold((0, 100.), |(min_idx, min_value), (idx, value)| {
                    if *value < min_value && *value > last_min {
                        (idx, *value)
                    } else {
                        (min_idx, min_value)
                    }
                });
        last_min = value;
        indices.push(idx);
    }
    indices
}

/// non-linear problem
fn model_to_fit(a: f32, b: f32) -> f32 {
    assert!(a >= -1. && a <= 1.);
    assert!(b >= -1. && b <= 1.);
    (a.powf(2.) + b.powf(2.)).abs() / 2_f32
}

/// test specimen on 100 data point, and return the mean squared
/// error of the result
fn compute_specimen_score(specimen: &Specimen<f32>) -> f32 {
    let mut specimen = specimen.clone();
    let dataset_size: usize = 100;
    // Build a simple dataset for both inputs
    let dataset_a: Vec<f32> = (0..dataset_size)
        .map(|i| (i as f32 + 0.5) * (2. / dataset_size as f32) - 1.)
        .collect();
    let dataset_b: Vec<f32> = (0..dataset_size)
        .map(|i| 1. - (i as f32 + 0.5) * (2. / dataset_size as f32))
        .collect();
    // compute the squared difference between the spcimen ANN output and the model to fit
    // for each data point
    let mut squared_errors: Vec<f32> = Vec::with_capacity(dataset_size);
    for i in 0..dataset_size {
        let (a, b) = (dataset_a[i], dataset_b[i]);
        specimen.update_input(&[a, b]);
        let specimen_output = specimen.evaluate()[0];
        let model_output = model_to_fit(a, b);
        squared_errors.push((model_output - specimen_output).powf(2.));
    }
    // return the RMSE
    let error_sum = squared_errors.iter().fold(0., |sum, err| sum + err);
    error_sum / (dataset_size as f32)
}


///
/// Global algorythm:
///
/// // init step
/// build a set of individuals, with:
///     - the same ANN topography
///     - random weights
///
/// // evolution stepS
/// for i in 0..infinity {
///     
///     // selection step
///     apply fitness function on each individual
///     select `N` best, drop others
///
///     // reproduction step
///     for pair in pairs_in_set {
///         align each individual genome to each other
///         merge genomes => new individual
///     }
///     select new individuals and drop old ones
///
///     // mutation step
///     if i % (big_number) == 0 {
///         do structural mutation, ether:
///             - add a node
///             - add a connexion
///             - delete a connexion
///     } else {
///         do weight mutation
///     }
/// }
///
///


fn _basic() {
    let population_size = 10;
    // build population
    let mut population = init_population(
        population_size, // size of population
        2,               // nb of input node in each ANN
        1,               // nb of output node in each ANN
    );

    /* EVOLUTION */
    loop {
        /* SELECTION */
        // Evalute each specimen against test data and then compute the fitness
        // score of each specimen
        let scores: Vec<f32> = population
            .species
            .iter()
            .map(|specimen| compute_specimen_score(specimen))
            .collect();

        // select the best half of the population
        let bests: Vec<Specimen<f32>> = _n_argmin(&scores, population_size / 2)
            .iter()
            .map(|idx| population.species[*idx].clone())
            .collect();

        /* REPRODUCTION */
        // build new set
        let mut new_specimens: Vec<Specimen<f32>> = Vec::new();
        for i in 0..bests.len() {
            for j in (i + 1)..bests.len() {
                new_specimens.push(Specimen::crossover(&bests[i], &bests[j]));
            }
        }
        // drop old set of individuals, and replace it by their offspring
        population.species = new_specimens;

        /* MUTATION */
        // ann mutation
        for specimen in population.species.iter_mut() {
            specimen.parametric_mutation();
        }

        println!("{:?}", scores);
    }
}


/// Fits `model_to_fit` with EANT2: weight tuning every cycle, a structure step every
/// `cycle_per_structure` cycles. After each structure step, logs the best accepted specimen, the
/// genome sizes and the timings. Exits with status 1 if the best accepted fitness ever decreases
/// or fails to improve over generation 1.
fn test_exploitation_correctness_on_basic_equation() {
    use std::time::{Duration, Instant};

    let export: bool = true;

    let population_size: usize = 20;
    let cycle_per_structure: usize = 50;
    let generations: usize = 200;
    let mut population = init_population(population_size, 2, 1);

    let mut first_best: Option<f32> = None;
    let mut prev_best = f32::NEG_INFINITY;
    let mut score_time = Duration::default();
    for cycle in 1..=generations * cycle_per_structure {
        // Try new weights.
        population.exploitation();

        let start = Instant::now();
        let scores: Vec<f32> = population
            .species
            .par_iter()
            .map(|specimen| {
                let score: f32 = 100.0 * compute_specimen_score(specimen);
                if score.is_finite() && score < 999.0 {
                    score
                } else {
                    999.0
                }
            })
            .collect();
        score_time += start.elapsed();

        // High score needs to represent a better fitness.
        for (specimen, score) in population.species.iter_mut().zip(&scores) {
            specimen.fitness = -score;
        }

        if cycle % cycle_per_structure == 0 {
            let start = Instant::now();
            population.evolve();
            let us_per_evolve = start.elapsed().as_secs_f64() * 1e6;
            let us_per_score =
                score_time.as_secs_f64() * 1e6 / (cycle_per_structure * population_size) as f64;
            score_time = Duration::default();

            let generation = cycle / cycle_per_structure;
            let best = &population.species[0];
            let lengths: Vec<usize> = population.species.iter().map(|s| s.ann.genome.len()).collect();
            println!(
                "gen {:>4} best_fitness {:.6} best_error {:.6} best_len {} mean_len {:.1} max_len {} us_per_score {:.1} us_per_evolve {:.1}",
                generation,
                best.fitness,
                -best.fitness,
                best.ann.genome.len(),
                lengths.iter().sum::<usize>() as f32 / lengths.len() as f32,
                lengths.iter().max().unwrap(),
                us_per_score,
                us_per_evolve,
            );

            if first_best.is_none() {
                first_best = Some(best.fitness);
            }
            if !best.fitness.is_finite() || best.fitness < prev_best {
                eprintln!(
                    "gate failed at gen {}: best fitness {} after {}",
                    generation, best.fitness, prev_best
                );
                std::process::exit(1);
            }
            prev_best = best.fitness;
        }
    }

    let final_error = -population.species[0].fitness;
    // 100 x MSE of the best accepted specimen.
    println!("final best_error {:.6}", final_error);

    let first_error = -first_best.expect("at least one generation ran");
    if !(final_error < first_error) {
        eprintln!(
            "gate failed: final best_error {:.6} did not improve over gen 1 {:.6}",
            final_error, first_error
        );
        std::process::exit(1);
    }

    if export {
        println!("Exporting viusalisation...");

        population.sort_species_by_fitness();
        population.species.reverse();

        population.render("tmp/basic/", false, false);
    }
}


fn main() {
    test_exploitation_correctness_on_basic_equation();
    // basic();
}
