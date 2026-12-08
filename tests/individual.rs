//! Integration tests for the public `Specimen` and `Network` APIs.

use std::collections::HashSet;
use std::error::Error as StdError;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use fluffy_penguin::cge::{Allele, Network};
use fluffy_penguin::error::ErrorKind;
use fluffy_penguin::genetic_algorithm::{Population, Specimen};

static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn next_id() -> usize {
    TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
}

struct TempPath(PathBuf);

impl TempPath {
    fn unique(prefix: &str, ext: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "fluffy_penguin_ind_{prefix}_{}_{}.{ext}",
            std::process::id(),
            next_id()
        ));
        Self(path)
    }

    fn bare(prefix: &str, ext: &str) -> Self {
        let path = PathBuf::from(format!(
            "fluffy_penguin_ind_{prefix}_{}_{}.{ext}",
            std::process::id(),
            next_id()
        ));
        assert_eq!(path.parent(), Some(Path::new("")));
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

struct TempDir(PathBuf);

impl TempDir {
    fn unique(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "fluffy_penguin_ind_dir_{prefix}_{}_{}",
            std::process::id(),
            next_id()
        ));
        Self(path)
    }

    fn as_path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn construction_and_genome_inspection() {
    let input_size = 3;
    let output_size = 2;
    let specimen = Specimen::new(input_size, output_size);

    assert_eq!(specimen.input_size(), input_size);
    assert_eq!(specimen.output_size(), output_size);
    assert!(specimen.fitness.is_nan());
    assert!(!specimen.is_tuned());
    assert_eq!(specimen.tuning_stop(), None);

    let ann = specimen.ann();
    assert_eq!(ann.input_size(), input_size);
    assert_eq!(ann.output_size(), output_size);
    assert!(ann.is_valid());
    assert!(ann.alpha().is_finite() && ann.alpha() >= 0.0);

    let genome = ann.genome();
    assert_eq!(genome.len(), output_size * (1 + input_size));

    let mut seen_gins = HashSet::new();
    for (out_idx, chunk) in genome.chunks_exact(1 + input_size).enumerate() {
        let neuron = &chunk[0];
        assert!(neuron.is_neuron());
        assert_eq!(neuron.allele(), Allele::Neuron { id: out_idx });
        assert!(neuron.gin() > 0);
        assert!(seen_gins.insert(neuron.gin()));
        assert!(neuron.weight().is_finite() && (-1.0..=1.0).contains(&neuron.weight()));

        for (in_idx, input_node) in chunk[1..].iter().enumerate() {
            assert!(!input_node.is_neuron());
            assert_eq!(input_node.allele(), Allele::Input { label: in_idx });
            assert!(input_node.gin() > 0);
            assert!(seen_gins.insert(input_node.gin()));
            assert!(
                input_node.weight().is_finite() && (-1.0..=1.0).contains(&input_node.weight())
            );
        }
    }

    // Standalone Network public construction and evaluation in exact root order [N0, N1, N2].
    let mut net = Network::new(2, 3);
    assert_eq!(net.input_size(), 2);
    assert_eq!(net.output_size(), 3);
    assert!(net.is_valid());
    assert_eq!(net.genome().len(), 9);
    net.set_alpha(0.0);
    assert_eq!(net.alpha(), 0.0);
    let inputs = [0.5_f32, -0.25_f32];
    let expected: Vec<f32> = net
        .genome()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|chunk| {
            let sum = inputs[0] * chunk[1].weight() + inputs[1] * chunk[2].weight();
            sum * chunk[0].weight()
        })
        .collect();
    net.update_input(&inputs);
    let out1 = net.evaluate();
    assert_eq!(out1.len(), 3);
    for (idx, (&got, &want)) in out1.iter().zip(&expected).enumerate() {
        assert!(
            (got - want).abs() < 1e-6,
            "output[{idx}] = {got}, expected root N{idx} = {want}"
        );
    }
    net.reset_state();
    assert_eq!(net.evaluate(), out1);
}

#[test]
fn evaluate_set_alpha_and_reset_state() {
    let mut specimen = Specimen::new(2, 1);
    specimen.update_input(&[0.5, -0.75]);

    let first_output = specimen.evaluate();
    assert_eq!(first_output.len(), 1);
    assert!(first_output[0].is_finite());

    specimen.reset_state();
    assert_eq!(specimen.evaluate(), first_output);

    specimen.fitness = 42.0;
    specimen.set_alpha(2.5);
    assert_eq!(specimen.ann().alpha(), 2.5);
    assert!(specimen.fitness.is_nan());
    assert!(!specimen.is_tuned());
    assert_eq!(specimen.tuning_stop(), None);

    specimen.set_alpha(0.0);
    assert_eq!(specimen.ann().alpha(), 0.0);
    assert!(specimen.fitness.is_nan());

    // `set_alpha` also resets a tuned specimen's tuning state and fitness.
    let mut pop = Population::with_seed(2, 2, 1, 11);
    pop.set_max_tuning_steps(1);
    while !pop.is_tuned() {
        pop.exploitation();
        for s in pop.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
            s.update_input(&[0.25, -0.5]);
            let y = s.evaluate()[0];
            s.fitness = -(y - 0.1).powi(2);
        }
    }
    let tuned = &mut pop.species_mut()[0];
    assert!(tuned.is_tuned());
    assert!(tuned.tuning_stop().is_some());
    assert!(!tuned.fitness.is_nan());

    tuned.set_alpha(4.0);
    assert_eq!(tuned.ann().alpha(), 4.0);
    assert!(tuned.fitness.is_nan());
    assert!(!tuned.is_tuned());
    assert_eq!(tuned.tuning_stop(), None);
}

#[test]
fn save_load_round_trip_and_nested_parent_dir() {
    let dir = TempDir::unique("roundtrip");
    let nested_path = dir.as_path().join("nested").join("dir").join("specimen.flpg");

    let mut specimen = Specimen::new(3, 2);
    specimen.set_alpha(0.25);
    specimen.fitness = -3.75;
    let input = [1.0, -0.5, 0.25];
    specimen.update_input(&input);
    let expected_out = specimen.evaluate();
    specimen.reset_state();

    specimen
        .save_to_file(&nested_path)
        .expect("saving specimen into nested directories should succeed");

    let mut loaded =
        Specimen::load_from_file(&nested_path).expect("loading saved specimen should succeed");

    assert_eq!(loaded.input_size(), specimen.input_size());
    assert_eq!(loaded.output_size(), specimen.output_size());
    assert!(loaded.ann().is_valid());
    assert_eq!(loaded.ann().alpha().to_bits(), specimen.ann().alpha().to_bits());
    assert_eq!(loaded.fitness.to_bits(), specimen.fitness.to_bits());
    assert_eq!(loaded.ann().genome().len(), specimen.ann().genome().len());
    for (orig, got) in specimen.ann().genome().iter().zip(loaded.ann().genome()) {
        assert_eq!(orig.allele(), got.allele());
        assert_eq!(orig.gin(), got.gin());
        assert_eq!(orig.weight().to_bits(), got.weight().to_bits());
        assert_eq!(orig.is_neuron(), got.is_neuron());
    }

    loaded.update_input(&input);
    assert_eq!(loaded.evaluate(), expected_out);
}

#[test]
fn save_load_bare_filename() {
    let bare_path = TempPath::bare("bare_specimen", "flpg");

    let mut specimen = Specimen::new(2, 1);
    specimen.fitness = 1.5;
    specimen
        .save_to_file(bare_path.as_path())
        .expect("saving to a bare filename must not fail in ensure_parent_dir");

    let loaded =
        Specimen::load_from_file(bare_path.as_path()).expect("loading bare filename should succeed");
    assert_eq!(loaded.ann(), specimen.ann());
    assert_eq!(loaded.fitness.to_bits(), specimen.fitness.to_bits());
}

#[test]
fn load_errors_missing_corrupt_and_trailing_bytes() {
    // Missing file -> ErrorKind::Io.
    let missing = TempPath::unique("missing", "flpg");
    let err = Specimen::load_from_file(missing.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Io(_)),
        "expected ErrorKind::Io for missing file, got {err:?}"
    );
    assert!(err.source().is_some());

    // Wrong header / garbage bytes -> ErrorKind::Serialization.
    let corrupt = TempPath::unique("corrupt", "flpg");
    fs::write(corrupt.as_path(), b"not a valid fluffy-penguin save").unwrap();
    let err = Specimen::load_from_file(corrupt.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for corrupt file, got {err:?}"
    );

    // Valid header with truncated/corrupt payload -> ErrorKind::Serialization.
    let truncated = TempPath::unique("truncated", "flpg");
    fs::write(truncated.as_path(), b"FLPG\x01S\xff\xff").unwrap();
    let err = Specimen::load_from_file(truncated.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for truncated payload, got {err:?}"
    );

    // Valid specimen file with trailing bytes -> ErrorKind::Serialization.
    let trailing = TempPath::unique("trailing", "flpg");
    Specimen::new(2, 1)
        .save_to_file(trailing.as_path())
        .expect("save specimen");
    let mut bytes = fs::read(trailing.as_path()).unwrap();
    bytes.push(0x42);
    fs::write(trailing.as_path(), bytes).unwrap();
    let err = Specimen::load_from_file(trailing.as_path()).unwrap_err();
    assert!(
        matches!(err.kind(), ErrorKind::Serialization(_)),
        "expected ErrorKind::Serialization for trailing bytes, got {err:?}"
    );
}

#[test]
fn render_to_dot_and_render_invalid_paths() {
    let specimen = Specimen::new(2, 1);

    // DOT output with quoted/escaped graph name and edge weights.
    let dot_path = TempPath::unique("network", "dot");
    specimen
        .ann()
        .render_to_dot(dot_path.as_path(), "spec \"quoted\"\nname", true, true)
        .expect("render_to_dot should succeed");

    let dot = fs::read_to_string(dot_path.as_path()).expect("read generated DOT");
    assert!(
        dot.starts_with("digraph \"spec \\\"quoted\\\" name\" {\n"),
        "unexpected DOT header:\n{dot}"
    );
    assert!(dot.ends_with("}\n"), "DOT must end with closing brace:\n{dot}");
    assert!(!dot.contains("{{"), "DOT must not contain stray '{{':\n{dot}");
    assert!(dot.contains("I0 -> N0[label=\""), "missing I0 -> N0 edge:\n{dot}");
    assert!(dot.contains("I1 -> N0[label=\""), "missing I1 -> N0 edge:\n{dot}");

    // DOT output without jumper clusters or weight labels.
    let dot_plain_path = TempPath::unique("network_plain", "dot");
    specimen
        .ann()
        .render_to_dot(dot_plain_path.as_path(), "plain", false, false)
        .expect("render_to_dot without weights should succeed");
    let dot_plain = fs::read_to_string(dot_plain_path.as_path()).expect("read plain DOT");
    assert!(dot_plain.starts_with("digraph \"plain\" {\n"));
    assert!(!dot_plain.contains("{{"));
    assert!(!dot_plain.contains("cluster_2"));
    assert!(dot_plain.contains("I0 -> N0[label=\"\"];"));
    assert!(dot_plain.contains("I1 -> N0[label=\"\"];"));

    // Specimen::render must reject empty and directory-only paths with ErrorKind::Render.
    for invalid in ["", "/"] {
        let err = specimen.render(invalid, "graph", false, false).unwrap_err();
        assert!(
            matches!(err.kind(), ErrorKind::Render(_)),
            "expected ErrorKind::Render for path '{invalid}', got {err:?}"
        );
    }
}
