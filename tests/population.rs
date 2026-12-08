//! Integration tests for the public `Population` API.

use std::error::Error as StdError;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use fluffy_penguin::error::ErrorKind;
use fluffy_penguin::genetic_algorithm::{Population, Specimen};

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempPath(PathBuf);

impl TempPath {
    fn unique(prefix: &str, ext: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "fluffy_penguin_pop_{prefix}_{}_{id}.{ext}",
            std::process::id(),
        ));
        Self(path)
    }

    fn as_path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Deterministic scoring function for 2-input, 1-output specimens.
fn score_specimen(specimen: &mut Specimen<f32>) -> f32 {
    const SAMPLES: &[([f32; 2], f32)] = &[
        ([-1.0, -1.0], 0.5),
        ([-0.5, 0.5], -0.25),
        ([0.25, -0.75], -0.1875),
        ([0.75, 0.5], 0.375),
        ([1.0, -0.25], -0.25),
    ];

    specimen.reset_state();
    let mut sq_err = 0.0_f32;
    for &(input, target) in SAMPLES {
        specimen.update_input(&input);
        let out = specimen.evaluate()[0];
        sq_err += (out - target).powi(2);
    }
    -sq_err / SAMPLES.len() as f32
}

fn run_generations(population: &mut Population<f32>, generations: usize) {
    for _ in 0..generations {
        while !population.is_tuned() {
            population.exploitation();
            for specimen in population
                .species_mut()
                .iter_mut()
                .filter(|s| !s.is_tuned())
            {
                specimen.fitness = score_specimen(specimen);
            }
        }
        population.evolve();
    }
}

fn assert_populations_bit_identical(a: &Population<f32>, b: &Population<f32>) {
    assert_eq!(a.generation(), b.generation());
    assert_eq!(a.species().len(), b.species().len());

    for (idx, (sa, sb)) in a.species().iter().zip(b.species()).enumerate() {
        assert_eq!(sa.input_size(), sb.input_size(), "specimen {idx} input_size");
        assert_eq!(
            sa.output_size(),
            sb.output_size(),
            "specimen {idx} output_size"
        );
        assert_eq!(
            sa.fitness.to_bits(),
            sb.fitness.to_bits(),
            "specimen {idx} fitness bits"
        );
        assert_eq!(sa.is_tuned(), sb.is_tuned(), "specimen {idx} is_tuned");
        assert_eq!(
            sa.tuning_stop(),
            sb.tuning_stop(),
            "specimen {idx} tuning_stop"
        );
        assert_eq!(
            sa.ann().alpha().to_bits(),
            sb.ann().alpha().to_bits(),
            "specimen {idx} alpha bits"
        );
        assert_eq!(
            sa.ann().genome().len(),
            sb.ann().genome().len(),
            "specimen {idx} genome length"
        );
        for (gene_idx, (ga, gb)) in sa
            .ann()
            .genome()
            .iter()
            .zip(sb.ann().genome())
            .enumerate()
        {
            assert_eq!(
                ga.allele(),
                gb.allele(),
                "specimen {idx} gene {gene_idx} allele"
            );
            assert_eq!(ga.gin(), gb.gin(), "specimen {idx} gene {gene_idx} gin");
            assert_eq!(
                ga.weight().to_bits(),
                gb.weight().to_bits(),
                "specimen {idx} gene {gene_idx} weight bits"
            );
        }
    }
}

#[test]
fn init_population() {
    let population_size = 10;
    let input_size = 2;
    let output_size = 1;

    let mut population = Population::new(population_size, input_size, output_size);
    population.set_lambda(5);

    assert_eq!(population.generation(), 0);
    assert_eq!(population.species().len(), population_size);

    for specimen in population.species() {
        assert_eq!(specimen.input_size(), input_size);
        assert_eq!(specimen.output_size(), output_size);
        assert!(specimen.ann().is_valid());
    }
}

#[test]
fn save_load() {
    let file = TempPath::unique("save_load", "flpg");
    let population_size: usize = 10;
    let mut population = Population::with_seed(population_size, 2, 1, 7);

    let inputs: Vec<[f32; 2]> = (0..population_size)
        .map(|i| {
            let x = (i as f32 - 4.5) * 1.75;
            let y = (4.5 - i as f32) * 1.25;
            [x, y]
        })
        .collect();

    let outputs: Vec<Vec<f32>> = population
        .species_mut()
        .iter_mut()
        .zip(&inputs)
        .map(|(specimen, input)| {
            specimen.update_input(input);
            specimen.evaluate()
        })
        .collect();

    population
        .save_to_file(file.as_path())
        .expect("Failed to save population to file.");
    let mut loaded_population =
        Population::load_from_file(file.as_path()).expect("Failed to load population from file.");

    assert_eq!(loaded_population.generation(), population.generation());
    assert_eq!(
        loaded_population.species().len(),
        population.species().len()
    );

    let new_outputs: Vec<Vec<f32>> = loaded_population
        .species_mut()
        .iter_mut()
        .zip(&inputs)
        .map(|(specimen, input)| {
            specimen.update_input(input);
            specimen.evaluate()
        })
        .collect();

    assert_eq!(
        outputs, new_outputs,
        "Computed outputs before and after save/load are not equal."
    );
}

#[test]
fn deterministic_with_seed_mutation_only() {
    let seed = 0xC0FF_EE01_u64;
    let mut pop_a = Population::with_seed(6, 2, 1, seed);
    let mut pop_b = Population::with_seed(6, 2, 1, seed);

    for pop in [&mut pop_a, &mut pop_b] {
        pop.set_lambda(3)
            .set_crossover_rate(0.0)
            .set_max_tuning_steps(2);
    }

    run_generations(&mut pop_a, 4);
    run_generations(&mut pop_b, 4);

    assert_eq!(pop_a.generation(), 4);
    assert!(pop_a.species().iter().all(|s| s.ann().is_valid()));
    assert!(
        pop_a.species().iter().any(|s| s.ann().genome().len() > 3),
        "expected structural mutations to grow at least one genome"
    );
    assert_populations_bit_identical(&pop_a, &pop_b);

    let mut pop_diff = Population::with_seed(6, 2, 1, seed.wrapping_add(1));
    pop_diff
        .set_lambda(3)
        .set_crossover_rate(0.0)
        .set_max_tuning_steps(2);
    run_generations(&mut pop_diff, 4);
    assert!(
        pop_a
            .species()
            .iter()
            .zip(pop_diff.species().iter())
            .any(|(a, b)| a.ann() != b.ann()),
        "different seeds must diverge"
    );
}

#[test]
fn deterministic_with_seed_with_crossover() {
    let seed = 0xDEAD_BEEF_4242_u64;
    let mut pop_a = Population::with_seed(8, 2, 1, seed);
    let mut pop_b = Population::with_seed(8, 2, 1, seed);

    for pop in [&mut pop_a, &mut pop_b] {
        pop.set_lambda(4)
            .set_crossover_rate(1.0)
            .set_max_tuning_steps(2);
    }

    // Multiple generations ensure gen 0 diversifies topologies and subsequent generations
    // keep >= 2 distinct seeds so crossover (rate = 1.0) actively runs.
    run_generations(&mut pop_a, 5);
    run_generations(&mut pop_b, 5);

    assert_eq!(pop_a.generation(), 5);
    assert!(pop_a.species().iter().all(|s| s.ann().is_valid()));
    assert!(
        pop_a.species().iter().any(|s| s.ann().genome().len() > 3),
        "expected crossover/mutation to produce non-minimal genomes"
    );
    assert_populations_bit_identical(&pop_a, &pop_b);

    let mut pop_diff = Population::with_seed(8, 2, 1, seed.wrapping_add(1));
    pop_diff
        .set_lambda(4)
        .set_crossover_rate(1.0)
        .set_max_tuning_steps(2);
    run_generations(&mut pop_diff, 5);
    assert!(
        pop_a
            .species()
            .iter()
            .zip(pop_diff.species().iter())
            .any(|(a, b)| a.ann() != b.ann()),
        "different seeds must diverge"
    );
}

#[test]
fn loaded_populations_with_same_seed_evolve_identically() {
    let save_path = TempPath::unique("resume_seed", "flpg");

    let mut initial = Population::with_seed(6, 2, 1, 1234);
    initial
        .set_lambda(3)
        .set_crossover_rate(0.5)
        .set_max_tuning_steps(2);
    run_generations(&mut initial, 2);
    assert_eq!(initial.generation(), 2);

    initial
        .save_to_file(save_path.as_path())
        .expect("save population before reloading");

    let mut loaded_a =
        Population::load_from_file(save_path.as_path()).expect("first load should succeed");
    let mut loaded_b =
        Population::load_from_file(save_path.as_path()).expect("second load should succeed");

    loaded_a.set_seed(987_654_321);
    loaded_b.set_seed(987_654_321);

    run_generations(&mut loaded_a, 3);
    run_generations(&mut loaded_b, 3);

    assert_eq!(loaded_a.generation(), 5);
    assert_populations_bit_identical(&loaded_a, &loaded_b);
}

#[test]
fn load_errors_missing_corrupt_trailing_and_wrong_header() {
    // Missing file -> ErrorKind::Io.
    let missing = TempPath::unique("missing", "flpg");
    let err = Population::load_from_file(missing.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Io(_)),
        "expected ErrorKind::Io for missing file, got {err:?}"
    );
    assert!(err.source().is_some());

    // Wrong magic/version header -> ErrorKind::Serialization.
    let wrong_header = TempPath::unique("wrong_header", "flpg");
    fs::write(wrong_header.as_path(), b"FLPG\x02P\x00\x01").unwrap();
    let err = Population::load_from_file(wrong_header.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for wrong header, got {err:?}"
    );

    // Cross-kind file (Specimen header instead of Population) -> ErrorKind::Serialization.
    let specimen_file = TempPath::unique("specimen_as_pop", "flpg");
    Specimen::new(2, 1)
        .save_to_file(specimen_file.as_path())
        .expect("save specimen");
    let err = Population::load_from_file(specimen_file.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for specimen file loaded as population, got {err:?}"
    );

    // Valid population header with corrupt/truncated payload -> ErrorKind::Serialization.
    let corrupt = TempPath::unique("corrupt_payload", "flpg");
    fs::write(corrupt.as_path(), b"FLPG\x01P\xff\xff").unwrap();
    let err = Population::load_from_file(corrupt.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for corrupt payload, got {err:?}"
    );

    // Valid saved population with trailing bytes -> ErrorKind::Serialization.
    let trailing = TempPath::unique("trailing_bytes", "flpg");
    Population::with_seed(4, 2, 1, 5)
        .save_to_file(trailing.as_path())
        .expect("save population");
    let mut bytes = fs::read(trailing.as_path()).unwrap();
    bytes.push(0x99);
    fs::write(trailing.as_path(), bytes).unwrap();
    let err = Population::load_from_file(trailing.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for trailing bytes, got {err:?}"
    );
}

#[test]
fn incompatible_specimen_fails_save_without_writing_file() {
    // Mismatched input_size.
    let mut pop_bad_in = Population::with_seed(4, 2, 1, 42);
    pop_bad_in.species_mut()[0] = Specimen::new(3, 1);

    let out_in = TempPath::unique("incompatible_in", "flpg");
    assert!(!out_in.as_path().exists());
    let err = pop_bad_in.save_to_file(out_in.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for mismatched input_size, got {err:?}"
    );
    assert!(
        !out_in.as_path().exists(),
        "failed save_to_file must not create a file on disk"
    );

    // Mismatched output_size.
    let mut pop_bad_out = Population::with_seed(4, 2, 1, 43);
    pop_bad_out.species_mut()[1] = Specimen::new(2, 2);

    let out_out = TempPath::unique("incompatible_out", "flpg");
    assert!(!out_out.as_path().exists());
    let err = pop_bad_out.save_to_file(out_out.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for mismatched output_size, got {err:?}"
    );
    assert!(
        !out_out.as_path().exists(),
        "failed save_to_file must not create a file on disk"
    );
}
