use fluffy_penguin::genetic_algorithm::{Population, Specimen};
use rayon::prelude::*;

fn init_population(population_size: usize, input_size: usize, output_size: usize) -> Population<f32> {
    Population::new(population_size, input_size, output_size)
}

/// non-linear problem
fn model_to_fit(a: f32, b: f32) -> f32 {
    assert!((-1. ..=1.).contains(&a));
    assert!((-1. ..=1.).contains(&b));
    (a.powf(2.) + b.powf(2.)).abs() / 2_f32
}

/// Scores a specimen in place (never clone a specimen: that would copy its tuning state) on 100
/// data points, and returns the mean squared error.
fn compute_specimen_score(specimen: &mut Specimen<f32>) -> f32 {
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


/// Fits `model_to_fit` with EANT2: CMA-ES tunes every specimen's weights until a stopping rule
/// fires, then `evolve()` takes the structure step. Logs every generation, the lowest error of any
/// candidate scored so far at exactly 50,000, 100,000 and 200,000 scores, and how each tuning run
/// ended. Exits with status 1 if the best fitness ever decreases between generations, fails to
/// improve over generation 1, or if `evolve()` can't advance.
fn test_exploitation_correctness_on_basic_equation() {
    use std::collections::BTreeMap;
    use std::time::Instant;

    let export: bool = true;

    let population_size: usize = 20;
    let min_generations: usize = 10;
    let min_scores: u64 = 200_000;
    let checkpoints: [u64; 3] = [50_000, 100_000, 200_000];
    let mut population = init_population(population_size, 2, 1);

    let mut first_best: Option<f32> = None;
    let mut prev_best = f32::NEG_INFINITY;
    let mut total_scores: u64 = 0;
    let mut generation_scores: u64 = 0;
    // The lowest error of any candidate scored so far, and its value at each checkpoint.
    let mut lowest_error = f32::INFINITY;
    let mut at_checkpoint: Vec<Option<f32>> = vec![None; checkpoints.len()];
    // How tuning runs ended, each specimen counted once: the specimens noted here are tallied
    // the next time the population is tuned.
    let mut stops: BTreeMap<String, usize> = BTreeMap::new();
    let mut noted: Vec<usize> = (0..population_size).collect();
    let mut generation: usize = 0;
    let run_start = Instant::now();
    let mut generation_start = Instant::now();

    while generation < min_generations || total_scores < min_scores {
        // Hand out the next weights to try.
        population.exploitation();

        // Score, in place, every specimen still tuning. High fitness is better.
        let errors: Vec<f32> = population
            .species_mut()
            .par_iter_mut()
            .filter(|specimen| !specimen.is_tuned())
            .map(|specimen| {
                let score: f32 = 100.0 * compute_specimen_score(specimen);
                let score = if score.is_finite() && score < 999.0 { score } else { 999.0 };
                specimen.fitness = -score;
                score
            })
            .collect();
        for error in errors {
            total_scores += 1;
            generation_scores += 1;
            lowest_error = lowest_error.min(error);
            for (checkpoint, value) in checkpoints.iter().zip(at_checkpoint.iter_mut()) {
                if total_scores == *checkpoint {
                    *value = Some(lowest_error);
                }
            }
        }

        if population.is_tuned() {
            for &i in &noted {
                let stop = population.species()[i].tuning_stop().expect("tuned");
                *stops.entry(format!("{:?}", stop)).or_insert(0) += 1;
            }

            let before = population.generation();
            population.evolve();
            if population.generation() == before {
                eprintln!("evolve() can't advance: no specimen has a real (non-NaN) score");
                std::process::exit(1);
            }
            generation += 1;
            noted = population
                .species()
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.is_tuned())
                .map(|(i, _)| i)
                .collect();

            let best = &population.species()[0];
            let lengths: Vec<usize> = population.species().iter().map(|s| s.ann().genome().len()).collect();
            println!(
                "gen {:>4} best_fitness {:.6} best_error {:.6} best_len {} mean_len {:.1} max_len {} scores {} total_scores {} ms {:.0}",
                generation,
                best.fitness,
                -best.fitness,
                best.ann().genome().len(),
                lengths.iter().sum::<usize>() as f32 / lengths.len() as f32,
                lengths.iter().max().unwrap(),
                generation_scores,
                total_scores,
                generation_start.elapsed().as_secs_f64() * 1e3,
            );
            generation_scores = 0;
            generation_start = Instant::now();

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

    let final_error = -population.species()[0].fitness;
    // 100 x MSE of the best specimen.
    println!("final best_error {:.6}", final_error);
    for (checkpoint, value) in checkpoints.iter().zip(&at_checkpoint) {
        println!("lowest_error_at {} {:.6}", checkpoint, value.expect("the run passes every checkpoint"));
    }
    println!("tuning_stops {:?}", stops);
    println!(
        "total_scores {} final_len {} wall_s {:.2}",
        total_scores,
        population.species()[0].ann().genome().len(),
        run_start.elapsed().as_secs_f64()
    );

    let first_error = -first_best.expect("at least one generation ran");
    if final_error.is_nan() || final_error >= first_error {
        eprintln!(
            "gate failed: final best_error {:.6} did not improve over gen 1 {:.6}",
            final_error, first_error
        );
        std::process::exit(1);
    }

    if export {
        println!("Exporting viusalisation...");

        population.sort_species_by_fitness();
        population.species_mut().reverse();

        population
            .render("tmp/basic/", false, false)
            .expect("Fail to render the population");
    }
}


fn main() {
    test_exploitation_correctness_on_basic_equation();
}
