//! This example demonstrate how well the algorithm performs on the traditional deep learning MNIST
//! problem.
//! Some work are still needed to tests the model on the a test portion of the dataset.

extern crate fluffy_penguin;
extern crate rayon;
extern crate rulinalg;
extern crate vision;

use fluffy_penguin::genetic_algorithm::{individual::Specimen, Population};
use rayon::prelude::*;
use rulinalg::utils;
use std::thread;
use vision::mnist::MNISTBuilder;

const STACK_SIZE: usize = 1000 * 2048 * 2048;
const DATASET_ROOT_PATH: &str = "tmp/mnist/";

const ROWS: usize = 28;
const COLS: usize = 28;
/// The images are shrunk to 7×7 (averaging 4×4 blocks): CMA-ES keeps an n×n covariance matrix per
/// specimen, so networks should stay at a few hundred weights.
const SMALL_SIDE: usize = 7;
const INPUT_SIZE: usize = SMALL_SIDE * SMALL_SIDE;
const LABEL_SIZE: usize = 10;
const DATASET_SIZE: usize = 1_000;
const TEST_DATASET_SIZE: usize = 1_000;


struct MnistDataset {
    train_imgs: [[f32; ROWS * COLS]; DATASET_SIZE],
    train_labels: [[f32; LABEL_SIZE]; DATASET_SIZE],
    #[allow(dead_code)]
    test_imgs: [[f32; ROWS * COLS]; TEST_DATASET_SIZE],
    #[allow(dead_code)]
    test_labels: [[f32; LABEL_SIZE]; TEST_DATASET_SIZE],
}


/// Loads the dataset into Vector of f32 values.
fn load_dataset() -> MnistDataset {
    let builder = MNISTBuilder::new();
    let mnist = builder
        .data_home(DATASET_ROOT_PATH)
        .verbose()
        .get_data()
        .unwrap_or_else(|_| panic!("Fail to build MNIST Dataset."));

    println!("train_imgs len = {}", mnist.train_imgs.len());
    println!("test_imgs len = {}", mnist.test_imgs.len());
    println!("train_labels len = {}", mnist.train_labels.len());
    println!("test_labels len = {}", mnist.test_labels.len());


    // Let's put everything on the stack for better performance.
    let mut train_imgs: [[f32; ROWS * COLS]; DATASET_SIZE] = [[0_f32; ROWS * COLS]; DATASET_SIZE];
    let mut train_labels: [[f32; LABEL_SIZE]; DATASET_SIZE] = [[0_f32; LABEL_SIZE]; DATASET_SIZE];

    // Cast u8 to f32 and build dataset output vectors.
    for image_idx in 0..DATASET_SIZE {
        for i in 0..mnist.train_imgs[image_idx].len() {
            train_imgs[image_idx][i] = f32::from(mnist.train_imgs[image_idx][i])
        }
        train_labels[image_idx][mnist.train_labels[image_idx] as usize] = 1_f32;
    }


    // Let's put everything on the stack for better performance.
    let mut test_imgs: [[f32; ROWS * COLS]; TEST_DATASET_SIZE] =
        [[0_f32; ROWS * COLS]; TEST_DATASET_SIZE];
    let mut test_labels: [[f32; LABEL_SIZE]; TEST_DATASET_SIZE] =
        [[0_f32; LABEL_SIZE]; TEST_DATASET_SIZE];

    // Cast u8 to f32 and build dataset output vectors.
    for image_idx in 0..TEST_DATASET_SIZE {
        for i in 0..mnist.test_imgs[image_idx].len() {
            test_imgs[image_idx][i] = f32::from(mnist.test_imgs[image_idx][i])
        }
        test_labels[image_idx][mnist.test_labels[image_idx] as usize] = 1_f32;
    }

    MnistDataset {
        train_imgs,
        train_labels,
        test_imgs,
        test_labels,
    }
}


/// This score function is a first dumb implementation, and means pretty much nothing in its current state.
/// It needs a lot of work in my opinion.
/// The 28×28 image averaged over 4×4 blocks into 7×7.
fn downscale(img: &[f32; ROWS * COLS]) -> [f32; INPUT_SIZE] {
    let block = ROWS / SMALL_SIDE;
    let mut small = [0_f32; INPUT_SIZE];
    for y in 0..SMALL_SIDE {
        for x in 0..SMALL_SIDE {
            let mut sum = 0.0;
            for dy in 0..block {
                for dx in 0..block {
                    sum += img[(y * block + dy) * COLS + x * block + dx];
                }
            }
            small[y * SMALL_SIDE + x] = sum / (block * block) as f32;
        }
    }
    small
}


/// Scores a specimen in place (never clone a specimen: that would copy its tuning state): the
/// number of correctly classified images.
fn compute_specimen_score(
    specimen: &mut Specimen<f32>,
    train_imgs: &[[f32; INPUT_SIZE]],
    train_labels: &[[f32; LABEL_SIZE]; DATASET_SIZE],
) -> f32 {
    let mut fitness = 0_f32;
    for (inputs, labels) in train_imgs.iter().zip(train_labels.iter()) {
        specimen.update_input(inputs);
        let specimen_output = specimen.evaluate();

        let model_argmax = utils::argmax(labels);
        let ann_argmax = utils::argmax(&specimen_output);

        if model_argmax.0 == ann_argmax.0 {
            fitness += 1.0;
        }
    }
    fitness
}


/// This is where the magic takes place.
fn train_model(md: &MnistDataset) {
    let train_imgs: Vec<[f32; INPUT_SIZE]> = md.train_imgs.iter().map(downscale).collect();
    let train_labels = md.train_labels;

    let population_size: usize = 32;
    let output_size: usize = 10;
    let generation_stop: usize = 1_000;

    let mut population: Population<f32> = Population::new(population_size, INPUT_SIZE, output_size);

    // Prints the header of our scoring implementation
    println!(
        "[{:>5}], \t{:>10}  , \t{:>10} , \t{:>10}",
        "generation", "best", "mean", "worst",
    );

    while population.generation_counter < generation_stop {
        // Hand out the next weights to try, then score, in place, every specimen still tuning.
        // High score needs to represent a better fitness.
        population.exploitation();
        population
            .species
            .par_iter_mut()
            .filter(|specimen| !specimen.is_tuned())
            .for_each(|specimen| specimen.fitness = compute_specimen_score(specimen, &train_imgs, &train_labels));

        if !population.is_tuned() {
            continue;
        }

        // Every specimen has finished tuning: log the settled scores, then take the structure step.
        let scores: Vec<f32> = population.species.iter().map(|s| s.fitness).filter(|f| !f.is_nan()).collect();
        if !scores.is_empty() {
            let best = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let worst = scores.iter().cloned().fold(f32::INFINITY, f32::min);
            let mean: f32 = scores.iter().sum::<f32>() / scores.len() as f32;
            println!(
                "[{:>5}], \t{:.6} , \t{:.6}, \t{:.6}",
                population.generation_counter, best, mean, worst,
            );
        }

        let before = population.generation_counter;
        population.evolve();
        if population.generation_counter == before {
            eprintln!("evolve() can't advance: no specimen has a real (non-NaN) score");
            std::process::exit(1);
        }

        // Save right after evolve(): every specimen then holds its best weights.
        if population.generation_counter % 10 == 0 {
            population
                .save_to_file(&format!(
                    "tmp/mnist/mnist_population_save_{:04}.postcard",
                    population.generation_counter
                ))
                .unwrap_or_else(|_| panic!("Fail to save MNIST's Population."));
        }
    }
}


fn print_mnist_img(j: usize, mnist: &MnistDataset) {
    // let's show the first values of the MNIST dataset to show how it's stored
    // in memory.
    let header: Vec<u8> = (0..10).map(|x| x as u8).collect();
    println!(">> label = {:?}", header);
    print!(
        ">> label = {:?}",
        mnist.train_labels[j]
            .iter()
            .map(|x| *x as u8)
            .collect::<Vec<u8>>()
    );
    for i in 0..ROWS * COLS {
        if i % COLS == 0 {
            println!();
        }
        print!("{:>4}", mnist.train_imgs[j][i]);
    }
    println!();
}


fn run() {
    let mnist = load_dataset();

    println!("Let's print the first 10 digits to check our dataset parsing.");
    for j in 0..10 {
        println!("[{:^3}]", j);
        print_mnist_img(j, &mnist);
        println!();
    }

    train_model(&mnist);
}


fn main() {
    // We want to allocate everything on the stack, so we need
    // to spawn a new thread with explicit stack size.
    let child = thread::Builder::new()
        .stack_size(STACK_SIZE)
        .spawn(run)
        .unwrap();

    // Wait for thread to join
    child.join().unwrap();
}
