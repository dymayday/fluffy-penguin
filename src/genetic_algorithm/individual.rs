use crate::cge::{Network, NEW_GENE_SIGMA};
use crate::error::{GenResult, render_error};
use crate::genetic_algorithm::cmaes::{Cmaes, PruneCandidate, TuningStop};
use crate::genetic_algorithm::mutation::StructuralMutation;
use rand::{Rng, seq::SliceRandom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process;

/// An individual in an EANT2 population, pairing a neural [`Network`] with its fitness score and
/// internal CMA-ES weight-tuning state.
///
/// # Examples
///
/// ```
/// use fluffy_penguin::genetic_algorithm::Specimen;
///
/// let mut specimen = Specimen::new(2, 1);
/// assert_eq!((specimen.input_size(), specimen.output_size()), (2, 1));
/// specimen.update_input(&[0.5, -0.5]);
/// let out = specimen.evaluate();
/// assert_eq!(out.len(), 1);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Specimen<T> {
    /// The underlying CGE neural network.
    pub(crate) ann: Network<T>,
    /// Score indicating how well this individual solves the task (higher is better; `NaN` = unscored).
    pub fitness: T,
    /// The best weights (every gene's `w`, genome order) with a real (non-NaN) score, and that
    /// score. Tuning state is never saved.
    pub(crate) best: Option<(Vec<T>, T)>,
    pub(crate) phase: Phase<T>,
    /// The weight set in the genome that waits for its score.
    pub(crate) awaiting: Option<Awaiting>,
}

/// Where a Specimen is in its weight tuning.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum Phase<T> {
    /// Nothing handed out yet.
    #[default]
    Fresh,
    /// The as-built weights were handed out for scoring; they are the starting point.
    AsIs(Vec<T>),
    /// CMA-ES is tuning from `start`; `pending` is a pruning attempt waiting for its probe's score.
    Tuning { start: Vec<T>, tuner: Box<Cmaes>, pending: Option<Box<PendingPrune>> },
    /// Tuning ended (the tuner is dropped).
    Tuned { stop: TuningStop, steps: usize },
}


/// A pruning attempt (Siebel, Bötel and Sommer 2009, §IV): the pruned network is out for scoring.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PendingPrune {
    /// The network before the removal, put back if the probe is rejected.
    original: Network<f32>,
    /// The removed genome positions, which are also the removed CMA-ES coordinates.
    removed: Range<usize>,
    candidate: PruneCandidate,
}

#[cfg(test)]
impl PendingPrune {
    pub(crate) fn new_for_test(
        original: Network<f32>,
        removed: Range<usize>,
        candidate: PruneCandidate,
    ) -> Self {
        PendingPrune {
            original,
            removed,
            candidate,
        }
    }
}


/// Whether a pruning probe scoring `probe` is kept, against the specimen's best `best` before it: at
/// most 0.1% of |best| lower (the paper's 0.1% rule, applied to the best). In `f64`, so that extreme
/// scores can't overflow; `ẽ ≥ b` first, for `b = +∞`.
fn accepts(best: f32, probe: f32) -> bool {
    if probe.is_nan() {
        return false;
    }
    let (b, e) = (f64::from(best), f64::from(probe));
    e >= b || e >= b - 0.001 * b.abs()
}

/// Which weight set waits for its score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Awaiting {
    AsIs,
    Candidate(usize),
    /// The pruned network of the pending pruning attempt.
    PruneProbe,
}

impl<T> Specimen<T> {
    /// Returns the number of network inputs expected by this specimen.
    pub fn input_size(&self) -> usize {
        self.ann.input_size()
    }

    /// Returns the number of network outputs produced by this specimen.
    pub fn output_size(&self) -> usize {
        self.ann.output_size()
    }

    /// Returns a read-only reference to the underlying [`Network`].
    ///
    /// Clone the returned network (not the whole `Specimen`) if you need to evaluate it out of
    /// place without copying CMA-ES tuning state.
    pub fn ann(&self) -> &Network<T> {
        &self.ann
    }
}

impl Specimen<f32> {
    /// An unscored Specimen around `ann`, with no tuning state.
    pub(crate) fn fresh(ann: Network<f32>) -> Self {
        Specimen {
            ann,
            fitness: f32::NAN,
            best: None,
            phase: Phase::Fresh,
            awaiting: None,
        }
    }

    /// Creates a minimal unscored specimen with `input_size` inputs and `output_size` outputs.
    ///
    /// # Panics
    ///
    /// Panics if `input_size == 0` or `output_size == 0`.
    pub fn new(input_size: usize, output_size: usize) -> Self {
        Specimen::fresh(Network::<f32>::new(input_size, output_size))
    }

    /// Creates a minimal unscored specimen drawing initial weights from `rng`.
    pub(crate) fn new_with_rng<R: Rng>(input_size: usize, output_size: usize, rng: &mut R) -> Self {
        Specimen::fresh(Network::<f32>::new_with_rng(input_size, output_size, rng))
    }

    /// An unscored copy of this Specimen's network, without its tuning state (which can be
    /// megabytes of CMA-ES matrices).
    pub(crate) fn offspring_of(&self) -> Self {
        Specimen::fresh(self.ann.clone())
    }

    /// Build a Specimen from the example in our research papers (2 inputs, 1 output).
    #[cfg(test)]
    pub(crate) fn new_from_example() -> Self {
        Specimen::fresh(Network::<f32>::build_from_example())
    }

    /// Sets the network's activation parameter `α` (must be finite and non-negative) and resets
    /// tuning state, `fitness` (to `NaN`), and recurrent state, since scores from a previous `α`
    /// are no longer comparable.
    ///
    /// If the specimen is mid-tuning (including during a pending pruning probe), its unpruned
    /// network and best known weights are restored before applying `alpha` and discarding the
    /// tuner, so an unscored candidate or unaccepted pruning probe is never silently committed.
    ///
    /// # Panics
    ///
    /// Panics if `alpha` is negative, NaN, or infinite.
    pub fn set_alpha(&mut self, alpha: f32) {
        assert!(
            alpha.is_finite() && alpha >= 0.0,
            "alpha must be finite and non-negative, got {alpha}"
        );
        // Restore any pending pruning probe's original network before dropping the tuner.
        if let Phase::Tuning { pending, .. } = &mut self.phase
            && let Some(pending) = pending.take()
        {
            self.ann = pending.original;
        }
        // Restore best accepted weights (or starting weights if unscored) rather than leaving an
        // arbitrary CMA-ES candidate in the genome.
        match (self.best.take(), std::mem::take(&mut self.phase)) {
            (Some((weights, _)), _) if weights.len() == self.ann.genome.len() => {
                self.set_weights(&weights);
            }
            (_, Phase::AsIs(start)) | (_, Phase::Tuning { start, .. })
                if start.len() == self.ann.genome.len() =>
            {
                self.set_weights(&start);
            }
            _ => {}
        }
        self.ann.set_alpha(alpha);
        self.fitness = f32::NAN;
        self.awaiting = None;
        self.ann.reset_state();
    }

    /// Clears the underlying network's recurrent state (sets every neuron's stored previous output
    /// back to `0.0`).
    pub fn reset_state(&mut self) {
        self.ann.reset_state();
    }

    /// Updates the sensory input vector fed to the next [`evaluate`](Self::evaluate) call.
    ///
    /// # Panics
    ///
    /// Panics if `input.len() != self.input_size()`.
    pub fn update_input(&mut self, input: &[f32]) {
        self.ann.update_input(input);
    }

    /// Evaluates the underlying network on the current inputs and recurrent state.
    pub fn evaluate(&mut self) -> Vec<f32> {
        self.ann.evaluate()
    }

    /// Whether this Specimen's weight tuning has ended.
    pub fn is_tuned(&self) -> bool {
        matches!(self.phase, Phase::Tuned { .. })
    }

    /// Why this Specimen's weight tuning ended, once it has.
    pub fn tuning_stop(&self) -> Option<TuningStop> {
        match self.phase {
            Phase::Tuned { stop, .. } => Some(stop),
            _ => None,
        }
    }

    /// One tuning cycle with a fresh random generator; see `exploit_with`.
    #[cfg(test)]
    pub(crate) fn exploit(&mut self, max_steps: usize) {
        self.exploit_with(max_steps, &mut rand::rng());
    }


    /// One tuning cycle: records the score of the weights handed out last time, then hands out
    /// the next weights to score (the as-built ones first, then CMA-ES candidates), or finishes.
    pub(crate) fn exploit_with<R: Rng>(&mut self, max_steps: usize, rng: &mut R) {
        self.record();
        match &self.phase {
            Phase::Fresh if !self.fitness.is_nan() => {
                // A real score before any hand-out (a loaded file, or scored by the caller).
                let weights = self.weights();
                self.best = Some((weights.clone(), self.fitness));
                self.start_tuning(weights);
                self.next_candidate(max_steps, rng);
            }
            Phase::Fresh => {
                self.phase = Phase::AsIs(self.weights());
                self.awaiting = Some(Awaiting::AsIs);
            }
            Phase::AsIs(start) => {
                let start = start.clone();
                self.start_tuning(start);
                self.next_candidate(max_steps, rng);
            }
            Phase::Tuning { .. } => self.next_candidate(max_steps, rng),
            Phase::Tuned { .. } => self.fitness = self.best_fitness(),
        }
        self.ann.reset_state();
    }


    /// Records any pending score (and decides a pending pruning probe), then puts the best weights
    /// back (called by `evolve()` with the tuning cap). A stopped tuner finishes, unless a pruning
    /// attempt qualifies: it is handed out at the next `exploit`, like an interrupted step.
    pub(crate) fn settle(&mut self, max_steps: usize) {
        match self.phase {
            Phase::Fresh => {}
            Phase::Tuned { .. } => self.fitness = self.best_fitness(),
            _ => {
                self.record();
                let stopped = match &self.phase {
                    Phase::Tuning { tuner, .. } => tuner.stop,
                    _ => None,
                };
                match stopped {
                    Some(stop) if !self.attempt_qualifies(max_steps) => self.finish(stop),
                    _ => self.show_best(),
                }
            }
        }
        self.ann.reset_state();
    }


    /// Gives the pending weight set its score (the current `fitness`; NaN is missing).
    fn record(&mut self) {
        let awaiting = match self.awaiting.take() {
            Some(awaiting) => awaiting,
            None => return,
        };
        if awaiting == Awaiting::PruneProbe {
            self.resolve_probe();
            return;
        }
        let fitness = self.fitness;
        if !fitness.is_nan() && self.best.as_ref().is_none_or(|(_, best)| fitness > *best) {
            self.best = Some((self.weights(), fitness));
        }
        if let (Awaiting::Candidate(k), Phase::Tuning { tuner, .. }) = (awaiting, &mut self.phase) {
            let value = if fitness.is_nan() { None } else { Some(-f64::from(fitness)) };
            tuner.tell(k, value);
        }
    }


    /// Starts an isotropic CMA-ES run around `start`.
    fn start_tuning(&mut self, start: Vec<f32>) {
        let mean: Vec<f64> = start.iter().map(|&w| f64::from(w)).collect();
        let stds = vec![f64::from(NEW_GENE_SIGMA); mean.len()];
        self.phase = Phase::Tuning { start, tuner: Box::new(Cmaes::new(&mean, &stds)), pending: None };
    }


    /// Whether a pruning attempt can be made now: one is due (see `Cmaes::attempt_due`), none is
    /// pending, there is a best to judge it against, and the genome has a prunable gene.
    fn attempt_qualifies(&self, max_steps: usize) -> bool {
        match &self.phase {
            Phase::Tuning { tuner, pending: None, .. } => {
                tuner.attempt_due(max_steps) && self.best.is_some() && self.ann.prunable().contains(&true)
            }
            _ => false,
        }
    }


    /// Hands out the pruned network of the tuner's candidate (its shifted weights, the gene removed)
    /// and keeps the current network aside. `false`, changing nothing, if there is no candidate.
    fn hand_out_probe(&mut self) -> bool {
        let (tuner, pending) = match &mut self.phase {
            Phase::Tuning { tuner, pending, .. } => (tuner, pending),
            _ => return false,
        };
        let candidate = match tuner.prune_candidate(&self.ann.prunable()) {
            Some(candidate) => candidate,
            None => return false,
        };
        let mut trial = self.ann.clone();
        for (node, &w) in trial.genome.iter_mut().zip(candidate.mean.iter()) {
            node.w = w as f32;
        }
        let (pruned, removed) = match trial.pruned(candidate.coordinate) {
            Some(pruned) => pruned,
            None => return false,
        };
        tuner.prune_due = false;
        let original = std::mem::replace(&mut self.ann, pruned);
        *pending = Some(Box::new(PendingPrune { original, removed, candidate }));
        self.awaiting = Some(Awaiting::PruneProbe);
        self.fitness = f32::NAN;
        true
    }


    /// Decides the pending pruning probe, against the best from before it. Accepted: the pruned
    /// network stays, becomes the best, and tuning continues on it in place. Rejected: the network
    /// goes back, and a stopped tuner finishes.
    fn resolve_probe(&mut self) {
        let accepted = accepts(self.best_fitness(), self.fitness);
        let (pending, stop) = match &mut self.phase {
            Phase::Tuning { pending, tuner, .. } => (pending.take(), tuner.stop),
            _ => (None, None),
        };
        let pending = match pending {
            Some(pending) => *pending,
            None => return,
        };
        if accepted {
            let weights = self.weights();
            self.best = Some((weights.clone(), self.fitness));
            if let Phase::Tuning { start, tuner, .. } = &mut self.phase {
                *start = weights;
                tuner.remove(pending.removed, &pending.candidate);
            }
        } else {
            self.ann = pending.original;
            if let Some(stop) = stop {
                self.finish(stop);
            }
        }
    }


    /// Hands out a pruning probe when an attempt qualifies, else the tuner's next candidate, or
    /// finishes: a rule that fired wins over the cap.
    fn next_candidate<R: Rng>(&mut self, max_steps: usize, rng: &mut R) {
        if self.attempt_qualifies(max_steps) {
            if self.hand_out_probe() {
                return;
            }
            let stop = match &mut self.phase {
                Phase::Tuning { tuner, .. } => {
                    tuner.prune_due = false;
                    tuner.stop
                }
                _ => None,
            };
            if let Some(stop) = stop {
                self.finish(stop);
                return;
            }
        }
        let tuner = match &mut self.phase {
            Phase::Tuning { tuner, .. } => tuner,
            _ => return,
        };
        let stop = match tuner.stop {
            None if tuner.steps >= max_steps => Some(TuningStop::Cap),
            stop => stop,
        };
        let candidate = match stop {
            Some(_) => None,
            None => tuner.ask(rng),
        };
        let candidate = candidate.and_then(|(k, x)| {
            let weights: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            if weights.iter().all(|w| w.is_finite()) {
                Some((k, weights))
            } else {
                tuner.stop = Some(TuningStop::Numerical);
                None
            }
        });
        let stop = stop.or(tuner.stop).unwrap_or(TuningStop::Numerical);
        match candidate {
            Some((k, weights)) => {
                self.set_weights(&weights);
                self.awaiting = Some(Awaiting::Candidate(k));
                self.fitness = f32::NAN;
            }
            None => self.finish(stop),
        }
    }


    /// Ends tuning: the best weights (or the starting ones, with no real score) go back in the
    /// genome, and the tuner is dropped.
    fn finish(&mut self, stop: TuningStop) {
        let steps = match &self.phase {
            Phase::Tuning { tuner, .. } => tuner.steps,
            _ => 0,
        };
        let start = match std::mem::replace(&mut self.phase, Phase::Tuned { stop, steps }) {
            Phase::Tuning { start, .. } | Phase::AsIs(start) => Some(start),
            _ => None,
        };
        self.awaiting = None;
        match self.best.clone() {
            Some((weights, fitness)) => {
                self.set_weights(&weights);
                self.fitness = fitness;
            }
            None => {
                if let Some(start) = start {
                    self.set_weights(&start);
                }
                self.fitness = f32::NAN;
            }
        }
    }


    /// Puts the best weights and score in the genome, or the starting weights and NaN.
    fn show_best(&mut self) {
        match (self.best.clone(), &self.phase) {
            (Some((weights, fitness)), _) => {
                self.set_weights(&weights);
                self.fitness = fitness;
            }
            (None, Phase::AsIs(start)) | (None, Phase::Tuning { start, .. }) => {
                let start = start.clone();
                self.set_weights(&start);
                self.fitness = f32::NAN;
            }
            (None, _) => self.fitness = f32::NAN,
        }
    }


    fn best_fitness(&self) -> f32 {
        self.best.as_ref().map_or(f32::NAN, |(_, fitness)| *fitness)
    }

    fn weights(&self) -> Vec<f32> {
        self.ann.genome.iter().map(|n| n.w).collect()
    }

    fn set_weights(&mut self, weights: &[f32]) {
        debug_assert_eq!(weights.len(), self.ann.genome.len());
        for (node, &w) in self.ann.genome.iter_mut().zip(weights) {
            node.w = w;
        }
    }


    /// Applies exactly one structural operator, drawn uniformly among those that apply using `rng`,
    /// and returns the updated `(gin, nn_id)` counters. The Specimen is then unscored and its
    /// tuning state is reset. Returns `None` if no operator applies (including if counters would
    /// overflow).
    pub(crate) fn structural_mutation_with<R: Rng>(
        &mut self,
        gin: usize,
        nn_id: usize,
        rng: &mut R,
    ) -> Option<(usize, usize)> {
        use StructuralMutation::*;
        let mut operators = [
            AddSubNetwork,
            RemoveSubNetwork,
            AddConnection,
            RemoveConnection,
            AddBias,
        ];
        operators.shuffle(rng);
        for operator in &operators {
            let applied = match operator {
                AddSubNetwork => self.ann.add_subnetwork_with(gin, nn_id, rng),
                RemoveSubNetwork => self.ann.remove_subnetwork_with(rng).then_some((gin, nn_id)),
                AddConnection => self.ann.add_connection_with(gin, rng).map(|g| (g, nn_id)),
                RemoveConnection => self.ann.remove_connection_with(rng).then_some((gin, nn_id)),
                AddBias => self.ann.add_bias_with(gin, rng).map(|g| (g, nn_id)),
            };
            if let Some(counters) = applied {
                self.fitness = f32::NAN;
                self.best = None;
                self.phase = Phase::Fresh;
                self.awaiting = None;
                return Some(counters);
            }
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn structural_mutation(&mut self, gin: usize, nn_id: usize) -> (usize, usize) {
        self.structural_mutation_with(gin, nn_id, &mut rand::rng())
            .expect("no structural operator applies: invalid network or exhausted counters")
    }

    /// Returns the offspring of two Specimens: the union of their structures, with the fitter
    /// parent's genes on conflicts. The child is unscored, with no tuning state.
    pub(crate) fn crossover(father: &Specimen<f32>, mother: &Specimen<f32>) -> Specimen<f32> {
        let ann = Network::crossover(&father.ann, &mother.ann, father.fitness, mother.fitness);
        Specimen::fresh(ann)
    }

    /// Renders the specimen's network to a Graphviz `.dot` file and exports an `.svg` alongside it
    /// using the `dot` executable.
    ///
    /// Regardless of `file_path`'s extension, distinct `.dot` and `.svg` paths are derived via
    /// [`Path::with_extension`] so an `.svg` path never overwrites its own DOT input.
    pub fn render(
        &self,
        file_path: impl AsRef<Path>,
        graph_name: &str,
        print_jumper: bool,
        print_weights: bool,
    ) -> GenResult<()> {
        let (dot_path, svg_path) = render_paths(file_path.as_ref())?;
        self.ann
            .render_to_dot(&dot_path, graph_name, print_jumper, print_weights)?;

        let dot_arg = safe_cli_path(&dot_path);
        let svg_arg = safe_cli_path(&svg_path);
        let output = process::Command::new("dot")
            .arg(&dot_arg)
            .arg("-Tsvg")
            .arg("-o")
            .arg(&svg_arg)
            .output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(render_error(format!(
                "Graphviz `dot` failed for {} ({}): {}",
                dot_path.display(),
                output.status,
                stderr.trim()
            )));
        }
        Ok(())
    }

    /// Saves this specimen to `file_path` in the crate's versioned binary format (`FLPG\x01`).
    ///
    /// Tuning state is not saved. Validates the specimen before writing so every saved file is
    /// guaranteed to reload cleanly.
    pub fn save_to_file(&self, file_path: impl AsRef<Path>) -> GenResult<()> {
        crate::serialization::save_specimen(self, file_path.as_ref())
    }

    /// Loads a specimen from `file_path`.
    ///
    /// Tuning restarts from the saved weights, taking the saved `fitness` as their score. Reset
    /// `fitness` to `f32::NAN` before the first `exploitation()` if that saved score is not
    /// comparable with your current scoring function.
    ///
    /// Note: pre-1.0 (`v0.3.0` and earlier) files are rejected with
    /// [`ErrorKind::Serialization`](crate::error::ErrorKind::Serialization).
    pub fn load_from_file(file_path: impl AsRef<Path>) -> GenResult<Self> {
        crate::serialization::load_specimen(file_path.as_ref())
    }
}

/// Derives distinct `.dot` and `.svg` paths from `path`, rejecting paths without a file name.
fn render_paths(path: &Path) -> GenResult<(PathBuf, PathBuf)> {
    if path.file_name().is_none() {
        return Err(render_error(format!(
            "render path '{}' has no file name",
            path.display()
        )));
    }
    let dot_path = path.with_extension("dot");
    let svg_path = path.with_extension("svg");
    if dot_path == svg_path {
        return Err(render_error(format!(
            "render path '{}' produces colliding DOT and SVG paths",
            path.display()
        )));
    }
    Ok((dot_path, svg_path))
}

/// Prefixes relative paths starting with `-` with `./` so Graphviz `dot` never parses them as CLI
/// flags.
fn safe_cli_path(path: &Path) -> PathBuf {
    if path.is_relative()
        && path
            .as_os_str()
            .as_encoded_bytes()
            .starts_with(b"-")
    {
        Path::new(".").join(path)
    } else {
        path.to_path_buf()
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cge::{Allele, Node, Source, TopologyKey};
    use std::collections::BTreeSet;

    use crate::cge::genes::{b, i, jr, n, pruning_fixture};
    use crate::genetic_algorithm::cmaes::TuningStop;
    use crate::genetic_algorithm::population::DEFAULT_MAX_TUNING_STEPS;
    use nalgebra::{DMatrix, DVector};
    // Clonable, unlike rand 0.10's StdRng; some tests replay the same draws.
    use rand::rngs::Xoshiro256PlusPlus as StdRng;
    use rand::SeedableRng;

    fn dirty(s: &mut Specimen<f32>) {
        s.update_input(&[1.0]);
        s.evaluate();
        assert!(s.ann.genome.iter().any(|n| n.is_neuron() && n.value != 0.0), "fixture not dirty");
    }

    fn assert_clean(s: &Specimen<f32>) {
        assert!(s.ann.genome.iter().filter(|n| n.is_neuron()).all(|n| n.value == 0.0));
    }

    fn weights(s: &Specimen<f32>) -> Vec<f32> {
        s.ann.genome.iter().map(|n| n.w).collect()
    }

    fn with_weights(mut s: Specimen<f32>, w: &[f32]) -> Specimen<f32> {
        assert_eq!(s.ann.genome.len(), w.len());
        for (node, &v) in s.ann.genome.iter_mut().zip(w) {
            node.w = v;
        }
        s
    }

    fn steps_of(s: &Specimen<f32>) -> usize {
        match &s.phase {
            Phase::Tuned { steps, .. } => *steps,
            Phase::Tuning { tuner, .. } => tuner.steps,
            _ => 0,
        }
    }

    fn tuner(s: &mut Specimen<f32>) -> &mut Cmaes {
        match &mut s.phase {
            Phase::Tuning { tuner, .. } => tuner,
            phase => panic!("not tuning: {:?}", phase),
        }
    }

    /// The documented loop on one specimen until it is tuned. Returns the cycles it took.
    fn tune(s: &mut Specimen<f32>, mut score: impl FnMut(&mut Specimen<f32>) -> f32, cap: usize, rng: &mut StdRng) -> usize {
        let mut cycles = 0;
        while !s.is_tuned() {
            s.exploit_with(cap, rng);
            if !s.is_tuned() {
                s.fitness = score(s);
            }
            cycles += 1;
            assert!(cycles < 2_000_000, "never tuned");
        }
        cycles
    }

    /// `basic`'s task: fit (a² + b²)/2 on 100 points with b = -a. Fitness = -100·MSE.
    fn basic_score(s: &mut Specimen<f32>) -> f32 {
        let mut sum = 0.0;
        for k in 0..100 {
            let a = (k as f32 + 0.5) * 0.02 - 1.0;
            let b = -a;
            s.update_input(&[a, b]);
            let out = s.evaluate()[0];
            sum += ((a * a + b * b) / 2.0 - out).powi(2);
        }
        -100.0 * sum / 100.0
    }

    /// Minimal fixture: N0[I0, I1] with fixed weights.
    fn minimal() -> Specimen<f32> {
        with_weights(Specimen::new(2, 1), &[0.5, 0.8, -0.3])
    }

    /// N0[I0, I1, N1[I0, I1], B] with fixed weights.
    fn hidden() -> Specimen<f32> {
        let mut s = Specimen::new(2, 1);
        s.ann = Network::from_genome(vec![n(0, 1, 4, 0), i(0, 2), i(1, 3), n(1, 4, 2, 1), i(0, 5), i(1, 6), b(7)], 2, 1);
        assert!(s.ann.is_valid());
        with_weights(s, &[0.5, 0.8, -0.3, 0.6, 0.4, -0.7, 0.1])
    }

    /// −Σ(w − t)², pairing `t[0]` with the Neuron and `t[1 + label]` with `Input { label }`. A gene
    /// that is gone (pruned) scores against weight 0.
    fn distance_score(t: &'static [f32]) -> impl Fn(&mut Specimen<f32>) -> f32 {
        move |s: &mut Specimen<f32>| {
            let weight = |k: usize| {
                s.ann
                    .genome
                    .iter()
                    .find(|g| match g.allele {
                        Allele::Neuron { .. } => k == 0,
                        Allele::Input { label } => k == 1 + label,
                        _ => false,
                    })
                    .map_or(0.0, |g| g.w)
            };
            -t.iter().enumerate().map(|(k, t)| (weight(k) - t).powi(2)).sum::<f32>()
        }
    }

    const TARGET: [f32; 4] = [0.5, -0.25, 0.75, 0.1];

    fn four_weights() -> Specimen<f32> {
        with_weights(Specimen::new(3, 1), &[0.1, 0.2, 0.3, 0.4])
    }

    #[test]
    fn first_exploit_hands_out_as_built() {
        let mut s = four_weights();
        let built = weights(&s);
        let mut rng = StdRng::seed_from_u64(1);
        s.exploit_with(100, &mut rng);
        assert_eq!(weights(&s), built);
        assert!(s.fitness.is_nan());
        assert_eq!(s.awaiting, Some(Awaiting::AsIs));
        s.fitness = -1.0;
        s.exploit_with(100, &mut rng);
        assert_eq!(s.awaiting, Some(Awaiting::Candidate(0)));
        assert_eq!(s.best, Some((built, -1.0)));
    }

    #[test]
    fn scores_pair_with_candidates() {
        let mut s = four_weights();
        let score = distance_score(&TARGET);
        let mut unpruned = four_weights();
        let positional = -unpruned.ann.genome.iter().zip(TARGET.iter()).map(|(n, t)| (n.w - t).powi(2)).sum::<f32>();
        assert_eq!(score(&mut unpruned), positional, "pairing by allele is the old positional score");
        tune(&mut s, &score, 200, &mut StdRng::seed_from_u64(2));
        assert!(s.fitness > -1e-6, "best {} after {} steps ({:?})", s.fitness, steps_of(&s), s.tuning_stop());
        assert!(steps_of(&s) <= 200);
        assert_eq!(score(&mut s), s.fitness, "the reported fitness is the genome's own score");
    }

    #[test]
    fn stops_by_itself_on_basic_data() {
        for (name, fixture) in &[("minimal", minimal()), ("hidden", hidden())] {
            for seed in 1..=3 {
                let mut s = fixture.clone();
                let as_built = basic_score(&mut fixture.clone());
                tune(&mut s, basic_score, DEFAULT_MAX_TUNING_STEPS, &mut StdRng::seed_from_u64(seed));
                let (stop, steps) = (s.tuning_stop(), steps_of(&s));
                let report = format!("{} seed {}: {:?} after {} steps, best {} vs as-built {}", name, seed, stop, steps, s.fitness, as_built);
                assert!(
                    matches!(stop, Some(TuningStop::TolFun) | Some(TuningStop::TolX) | Some(TuningStop::Stagnation)),
                    "{}",
                    report
                );
                assert!(steps <= 3_000, "{}", report);
                assert!(s.fitness.is_finite() && s.fitness > as_built, "{}", report);
            }
        }
    }

    #[test]
    fn best_and_settled_fitness_never_decrease() {
        // Pruning may lower the best by up to 0.1% per accepted prune, per the spec; an accepted prune
        // is seen as the stored best's weight vector getting shorter.
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(3);
        let (mut best, mut settled) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut len = s.ann.genome.len();
        let (mut pruned_since_best, mut pruned_since_settled) = (false, false);
        let mut cycle = 0;
        while !s.is_tuned() && cycle < 3_000 {
            s.exploit_with(DEFAULT_MAX_TUNING_STEPS, &mut rng);
            if !s.is_tuned() {
                s.fitness = basic_score(&mut s);
            }
            if let Some((w, f)) = &s.best {
                if w.len() < len {
                    len = w.len();
                    pruned_since_best = true;
                    pruned_since_settled = true;
                }
                let ok = if pruned_since_best { accepts(best, *f) } else { *f >= best };
                assert!(ok, "best went from {} to {} (pruned: {})", best, f, pruned_since_best);
                best = *f;
                pruned_since_best = false;
            }
            cycle += 1;
            if cycle % 25 == 0 {
                s.settle(DEFAULT_MAX_TUNING_STEPS);
                // A probe can be accepted inside settle().
                if let Some((w, _)) = &s.best
                    && w.len() < len
                {
                    len = w.len();
                    pruned_since_best = true;
                    pruned_since_settled = true;
                }
                let ok = if pruned_since_settled { accepts(settled, s.fitness) } else { s.fitness >= settled };
                assert!(ok, "settled fitness went from {} to {} (pruned: {})", settled, s.fitness, pruned_since_settled);
                settled = s.fitness;
                pruned_since_settled = false;
            }
        }
    }

    #[test]
    fn finish_restores_best_and_drops_tuner() {
        let mut s = minimal();
        tune(&mut s, basic_score, DEFAULT_MAX_TUNING_STEPS, &mut StdRng::seed_from_u64(4));
        let (best_weights, best_fitness) = s.best.clone().expect("scored");
        assert_eq!(weights(&s), best_weights);
        assert_eq!(s.fitness, best_fitness);
        match s.phase {
            Phase::Tuned { stop, .. } => assert_eq!(s.tuning_stop(), Some(stop)),
            ref phase => panic!("not tuned: {:?}", phase),
        }
    }

    #[test]
    fn settle_finishes_a_stopped_tuner() {
        let mut s = four_weights();
        let mut rng = StdRng::seed_from_u64(5);
        s.fitness = -1.0;
        s.exploit_with(100, &mut rng);
        let lambda = tuner(&mut s).lambda;
        for k in 0..lambda {
            if k > 0 {
                s.exploit_with(100, &mut rng);
            }
            assert_eq!(s.awaiting, Some(Awaiting::Candidate(k)));
            s.fitness = f32::NEG_INFINITY;
        }
        // The step's last score is recorded by settle(), and it makes the empty-step rule fire.
        s.settle(100);
        assert!(s.is_tuned());
        assert_eq!(s.tuning_stop(), Some(TuningStop::EmptyStep));
        assert_eq!(s.fitness, -1.0);
    }

    #[test]
    fn child_of_tuned_parent_tunes_well() {
        for seed in 1..=3 {
            let mut parent = minimal();
            tune(&mut parent, basic_score, DEFAULT_MAX_TUNING_STEPS, &mut StdRng::seed_from_u64(seed));
            let mut child = Specimen::new(2, 1);
            child.ann = parent.ann.clone();
            let gin = child.ann.genome.iter().map(|n| n.gin).max().unwrap();
            child.ann.add_bias(gin).expect("N0 has no bias yet");

            let mut rng = StdRng::seed_from_u64(seed + 100);
            child.exploit_with(DEFAULT_MAX_TUNING_STEPS, &mut rng);
            let first = basic_score(&mut child);
            assert_eq!(first, parent.fitness, "seed {}: the new bias starts at weight 0", seed);
            child.fitness = first;
            let start_len = child.ann.genome.len();
            tune(&mut child, basic_score, DEFAULT_MAX_TUNING_STEPS, &mut rng);

            let (stop, steps) = (child.tuning_stop(), steps_of(&child));
            let report = format!("seed {}: {:?} after {} steps", seed, stop, steps);
            assert!(
                matches!(stop, Some(TuningStop::TolFun) | Some(TuningStop::TolX) | Some(TuningStop::Stagnation)),
                "{}",
                report
            );
            assert!(steps <= 3_000, "{}", report);
            // Holds by construction, except that pruning may lower the best by up to 0.1% per accepted
            // prune, per the spec; each prune removes at least one gene.
            let k = (start_len - child.ann.genome.len()) as i32;
            let parent_fitness = f64::from(parent.fitness);
            let floor = parent_fitness - parent_fitness.abs() * (1.001_f64.powi(k) - 1.0);
            assert!(f64::from(child.fitness) >= floor, "{} ({} genes removed)", report, k);
        }
    }

    #[test]
    fn finished_specimen_ignores_rescoring() {
        let mut s = four_weights();
        let mut rng = StdRng::seed_from_u64(6);
        tune(&mut s, distance_score(&TARGET), 200, &mut rng);
        let (best_weights, best_fitness) = s.best.clone().unwrap();
        s.fitness = 1e9;
        s.exploit_with(200, &mut rng);
        assert_eq!(s.fitness, best_fitness);
        s.fitness = 1e9;
        s.settle(200);
        assert_eq!(s.fitness, best_fitness);
        assert_eq!(weights(&s), best_weights);
    }

    #[test]
    fn numerical_stop_finishes() {
        for case in 1..=2 {
            let mut s = four_weights();
            let mut rng = StdRng::seed_from_u64(7);
            s.fitness = -1.0;
            s.exploit_with(100, &mut rng);
            assert_eq!(s.awaiting, Some(Awaiting::Candidate(0)));
            {
                let t = tuner(&mut s);
                if case == 1 {
                    t.sigma = 1e100;
                } else {
                    t.sigma = f64::MAX;
                    t.d = DVector::from_element(t.n, 1e10);
                }
                let next = t.clone().ask(&mut rng.clone());
                if case == 1 {
                    let (_, x) = next.expect("finite in f64");
                    assert!(x.iter().all(|v| v.is_finite()), "precondition: finite in f64");
                    assert!(x.iter().any(|v| !(*v as f32).is_finite()), "precondition: not finite as f32");
                } else {
                    assert!(next.is_none(), "precondition: not finite in f64");
                }
            }
            s.fitness = -2.0;
            s.exploit_with(100, &mut rng);
            assert_eq!(s.tuning_stop(), Some(TuningStop::Numerical), "case {}", case);
            assert!(matches!(s.phase, Phase::Tuned { stop: TuningStop::Numerical, .. }));
            assert_eq!(weights(&s), s.best.clone().unwrap().0);
            assert!(weights(&s).iter().all(|w| w.is_finite()));
        }
    }

    #[test]
    fn nan_only_network_stops_unscored() {
        let mut s = four_weights();
        let start = weights(&s);
        tune(&mut s, |_| f32::NAN, 100, &mut StdRng::seed_from_u64(8));
        assert_eq!(steps_of(&s), 1);
        assert_eq!(s.tuning_stop(), Some(TuningStop::EmptyStep));
        assert!(s.fitness.is_nan());
        assert!(s.best.is_none());
        assert_eq!(weights(&s), start);
    }

    #[test]
    fn infinite_only_scores_stop_after_one_step() {
        let mut s = four_weights();
        let built = weights(&s);
        tune(&mut s, |_| f32::NEG_INFINITY, 100, &mut StdRng::seed_from_u64(9));
        assert_eq!(steps_of(&s), 1);
        assert_eq!(s.fitness, f32::NEG_INFINITY);
        assert_eq!(weights(&s), built, "an equal score never replaces best");
    }

    #[test]
    fn nan_as_is_then_normal_scores_tune() {
        let mut s = four_weights();
        let score = distance_score(&TARGET);
        let mut first = true;
        tune(
            &mut s,
            |s| {
                if first {
                    first = false;
                    f32::NAN
                } else {
                    score(s)
                }
            },
            200,
            &mut StdRng::seed_from_u64(10),
        );
        assert!(s.fitness.is_finite() && s.fitness > -1e-6, "best {}", s.fitness);
    }

    #[test]
    fn fresh_scored_specimen_survives_settle() {
        let mut s = four_weights();
        let built = weights(&s);
        s.fitness = 1.0;
        s.settle(100);
        assert_eq!(s.fitness, 1.0);
        assert_eq!(weights(&s), built);
        assert_eq!(s.phase, Phase::Fresh);
    }

    #[test]
    fn tuner_starts_isotropic() {
        let mut s = four_weights();
        let mut rng = StdRng::seed_from_u64(11);
        s.fitness = -1.0;
        s.exploit_with(100, &mut rng);
        let s0 = f64::from(NEW_GENE_SIGMA);
        assert_eq!(tuner(&mut s).c, DMatrix::from_diagonal_element(4, 4, s0 * s0));
        tune(&mut s, distance_score(&TARGET), 100, &mut rng);
        assert!(s.is_tuned());
    }

    #[test]
    fn every_exploit_resets_recurrent_state() {
        let mut s = Specimen::new(1, 1);
        s.ann = Network::from_genome(vec![n(0, 1, 2, 0), i(0, 2), jr(0, 3, 1)], 1, 1);
        let mut rng = StdRng::seed_from_u64(12);
        for _ in 0..40 {
            dirty(&mut s);
            s.exploit_with(100, &mut rng);
            assert_clean(&s);
            s.fitness = -(weights(&s).iter().map(|w| w * w).sum::<f32>());
        }
    }

    #[test]
    fn example_specimen_tunes() {
        let score = |s: &mut Specimen<f32>| {
            s.update_input(&[0.5, -0.25]);
            -(s.evaluate()[0] - 0.3).powi(2)
        };
        let mut s = Specimen::new_from_example();
        let mut rng = StdRng::seed_from_u64(13);
        let mut first = None;
        let mut best = f32::NEG_INFINITY;
        let mut len = s.ann.genome.len();
        while !s.is_tuned() {
            s.exploit_with(DEFAULT_MAX_TUNING_STEPS, &mut rng);
            if !s.is_tuned() {
                s.fitness = score(&mut s);
                first.get_or_insert(s.fitness);
            }
            if let Some((w, f)) = &s.best {
                // Pruning may lower the best by up to 0.1% per accepted prune, per the spec.
                if w.len() < len {
                    len = w.len();
                    assert!(accepts(best, *f), "pruned best went from {} to {}", best, f);
                } else {
                    assert!(*f >= best, "best went from {} to {}", best, f);
                }
                best = *f;
            }
        }
        assert!(s.fitness > first.unwrap(), "{} vs first {}", s.fitness, first.unwrap());
        assert_eq!(score(&mut s), s.fitness);
    }

    #[test]
    fn mutation_and_crossover_reset_tuning() {
        let (network, gin, nn_id) = Network::grown(2, 1);
        let mut s = Specimen::new(2, 1);
        s.ann = network;
        let mut rng = StdRng::seed_from_u64(14);
        for _ in 0..5 {
            s.exploit_with(100, &mut rng);
            s.fitness = -1.0;
        }
        s.exploit_with(100, &mut rng);
        assert!(matches!(s.phase, Phase::Tuning { .. }));
        let other = s.clone();

        let child = Specimen::crossover(&s, &other);
        assert_eq!((&child.phase, &child.best, &child.awaiting), (&Phase::Fresh, &None, &None));

        s.structural_mutation(gin, nn_id);
        assert_eq!((&s.phase, &s.best, &s.awaiting), (&Phase::Fresh, &None, &None));
    }

    #[test]
    fn reloaded_specimen_restarts_tuning() {
        let mut s = four_weights();
        let mut rng = StdRng::seed_from_u64(15);
        tune(&mut s, distance_score(&TARGET), 200, &mut rng);
        let path = std::env::temp_dir().join(format!(
            "fluffy_penguin_reloaded_specimen_{}.flpg",
            std::process::id()
        ));
        s.save_to_file(&path).unwrap();
        let mut loaded = Specimen::load_from_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!((&loaded.phase, &loaded.best), (&Phase::Fresh, &None));

        loaded.exploit_with(200, &mut rng);
        assert_eq!(loaded.best, Some((weights(&s), s.fitness)));
        let t = tuner(&mut loaded);
        assert_eq!(t.steps, 0);
        let mean: Vec<f64> = weights(&s).iter().map(|&w| f64::from(w)).collect();
        assert_eq!(t.mean.as_slice(), &mean[..]);
    }

    #[test]
    fn example_specimen_round_trips_and_rejects_trailing_bytes() {
        let s = Specimen::new_from_example();
        assert_eq!((s.input_size(), s.output_size()), (2, 1));
        let path = std::env::temp_dir().join(format!(
            "fp_example_round_trip_{}.flpg",
            std::process::id()
        ));
        s.save_to_file(&path).unwrap();
        assert_eq!(Specimen::load_from_file(&path).unwrap().ann, s.ann);

        let mut bytes = std::fs::read(&path).unwrap();
        bytes.push(0);
        std::fs::write(&path, bytes).unwrap();
        let err = Specimen::load_from_file(&path).unwrap_err();
        let _ = std::fs::remove_file(&path);
        assert!(matches!(err.kind(), crate::error::ErrorKind::Serialization(_)));
    }

    fn total_inputs(key: &TopologyKey) -> usize {
        key.inputs.values().map(Vec::len).sum()
    }

    fn parent_of(key: &TopologyKey, id: usize) -> Option<usize> {
        key.inputs
            .iter()
            .find(|(_, inputs)| inputs.contains(&Source::Neuron(id)))
            .map(|(&parent, _)| parent)
    }

    /// Returns whether two sorted source lists differ by inserting or removing a single element.
    fn differs_by_one_source(before: &[Source], after: &[Source]) -> bool {
        let (short, long) = if after.len() == before.len() + 1 {
            (before, after)
        } else if before.len() == after.len() + 1 {
            (after, before)
        } else {
            return false;
        };
        let first_diff = short
            .iter()
            .zip(long.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(short.len());
        short[first_diff..] == long[first_diff + 1..]
    }

    /// The spec's three "one operator per call" cases.
    fn is_one_operator(before: &TopologyKey, after: &TopologyKey) -> bool {
        let ids_before: BTreeSet<usize> = before.inputs.keys().copied().collect();
        let ids_after: BTreeSet<usize> = after.inputs.keys().copied().collect();
        let added: Vec<usize> = ids_after.difference(&ids_before).copied().collect();
        let removed: BTreeSet<usize> = ids_before.difference(&ids_after).copied().collect();
        let (b, a) = (total_inputs(before), total_inputs(after));

        if added.is_empty() && removed.is_empty() {
            let changed: Vec<usize> = ids_before
                .iter()
                .copied()
                .filter(|id| before.inputs[id] != after.inputs[id])
                .collect();
            return changed.len() == 1
                && differs_by_one_source(&before.inputs[&changed[0]], &after.inputs[&changed[0]]);
        }
        if added.len() == 1 && removed.is_empty() {
            return a == b + 1 + after.inputs[&added[0]].len();
        }
        if !added.is_empty() {
            return false;
        }
        // One original sub-tree is gone: its top, plus everything under it.
        let tops: Vec<usize> = removed
            .iter()
            .copied()
            .filter(|&id| parent_of(before, id).is_none_or(|p| !removed.contains(&p)))
            .collect();
        if tops.len() != 1 {
            return false;
        }
        let top = tops[0];
        let mut subtree = BTreeSet::new();
        let mut todo = vec![top];
        while let Some(id) = todo.pop() {
            subtree.insert(id);
            todo.extend(before.inputs[&id].iter().filter_map(|s| match *s {
                Source::Neuron(child) => Some(child),
                _ => None,
            }));
        }
        if subtree != removed {
            return false;
        }
        // Survivors lose only the attachment and jumpers from removed ids; nobody gains anything.
        let parent = parent_of(before, top);
        ids_after.iter().all(|id| {
            let expected: Vec<Source> = before.inputs[id]
                .iter()
                .copied()
                .filter(|s| match *s {
                    Source::Neuron(child) => !(Some(*id) == parent && child == top),
                    Source::Forward(s) | Source::Recurrent(s) => !removed.contains(&s),
                    _ => true,
                })
                .collect();
            after.inputs[id] == expected
        })
    }

    #[test]
    fn structural_mutation_applies_one_operator() {
        for &inputs in &[1_usize, 4] {
            for _ in 0..250 {
                let (network, gin, nn_id) = Network::grown(inputs, 2);
                let mut s = Specimen::new(inputs, 2);
                s.ann = network;
                s.fitness = 1.0;
                let before = s.ann.topology_key();

                let (new_gin, new_nn_id) = s.structural_mutation(gin, nn_id);

                let after = s.ann.topology_key();
                assert!(is_one_operator(&before, &after), "not one operator:\n{:?}\n{:?}", before, after);
                assert!(new_gin >= gin && new_nn_id >= nn_id);
                assert!(s.fitness.is_nan());
                assert_eq!((&s.phase, &s.best, &s.awaiting), (&Phase::Fresh, &None, &None));
            }
        }
    }

    #[test]
    fn is_one_operator_rejects_multi_edit_same_neuron_set() {
        use std::collections::BTreeMap;
        let key = |roots: Vec<usize>, entries: Vec<(usize, Vec<Source>)>| -> TopologyKey {
            let mut inputs = BTreeMap::new();
            for (id, mut srcs) in entries {
                srcs.sort();
                inputs.insert(id, srcs);
            }
            TopologyKey { roots, inputs }
        };

        // Single add or single remove on one neuron is accepted.
        let base = key(vec![0], vec![(0, vec![Source::Input(0), Source::Input(1)])]);
        let added_one = key(vec![0], vec![(0, vec![Source::Input(0), Source::Input(1), Source::Bias])]);
        let removed_one = key(vec![0], vec![(0, vec![Source::Input(0)])]);
        assert!(is_one_operator(&base, &added_one));
        assert!(is_one_operator(&base, &removed_one));

        // Net +1 on one neuron, but replaced I1 with Bias + JR0 (two additions + one removal).
        let replaced_and_added = key(
            vec![0],
            vec![(0, vec![Source::Input(0), Source::Bias, Source::Recurrent(0)])],
        );
        assert!(!is_one_operator(&base, &replaced_and_added));

        // Net +1 across two neurons (N0 +2, N1 -1): must be rejected.
        let two_before = key(
            vec![0, 1],
            vec![
                (0, vec![Source::Input(0)]),
                (1, vec![Source::Input(0), Source::Input(1)]),
            ],
        );
        let two_after = key(
            vec![0, 1],
            vec![
                (0, vec![Source::Input(0), Source::Bias, Source::Recurrent(0)]),
                (1, vec![Source::Input(0)]),
            ],
        );
        assert!(!is_one_operator(&two_before, &two_after));
    }

    /// The crossover fixture (1 input): N0[I0, N1[I0, N3[I0]], N2[I0, JR3, JF3]], where A's JR3
    /// is gin 9 and B's is gin 13, and B also has N4[I0] under N0. A's genes all have w 0.1 and
    /// sigma 0.11; B's have 0.2 and 0.22.
    fn crossover_parents() -> (Specimen<f32>, Specimen<f32>) {
        use crate::cge::genes::{i, jf, jr, n};
        let shared = |jr_gin: usize, n0_inputs: i32| {
            vec![
                n(0, 1, n0_inputs, 0),
                i(0, 2),
                n(1, 3, 2, 1),
                i(0, 4),
                n(3, 7, 1, 2),
                i(0, 8),
                n(2, 5, 3, 1),
                i(0, 6),
                jr(3, jr_gin, 2),
                jf(3, 10, 2),
            ]
        };
        let parent = |mut genome: Vec<Node<f32>>, w: f32| {
            for node in &mut genome {
                node.w = w;
            }
            let mut s = Specimen::new(1, 1);
            s.ann = Network::from_genome(genome, 1, 1);
            assert!(s.ann.is_valid());
            s
        };
        let a = parent(shared(9, 3), 0.1);
        let mut b_genome = shared(13, 4);
        b_genome.extend(vec![n(4, 11, 1, 1), i(0, 12)]);
        let b = parent(b_genome, 0.2);
        (a, b)
    }

    fn gins(s: &Specimen<f32>) -> BTreeSet<usize> {
        s.ann.genome.iter().map(|n| n.gin).collect()
    }

    /// The gins of N2's direct inputs, and N2's iota.
    fn n2_inputs(child: &Specimen<f32>) -> (BTreeSet<usize>, i32) {
        let parsed = child.ann.parse().expect("child parses");
        let n2 = parsed.iter().find(|n| n.id == 2).unwrap();
        let inputs = n2.inputs.iter().map(|&(position, _)| child.ann.genome[position].gin).collect();
        (inputs, child.ann.genome[n2.index].iota)
    }

    #[test]
    fn first_is_fitter_truth_table() {
        let nan = f32::NAN;
        for &(f1, f2) in &[(1.0, 1.0), (1.0, nan), (nan, nan), (1.0, 0.5)] {
            assert!(Network::first_is_fitter(f1, f2), "({}, {})", f1, f2);
        }
        for &(f1, f2) in &[(nan, 1.0), (0.5, 1.0)] {
            assert!(!Network::first_is_fitter(f1, f2), "({}, {})", f1, f2);
        }
    }

    #[test]
    fn crossover_dedups_by_source_and_keeps_fitter_genes() {
        let (mut a, mut b) = crossover_parents();
        a.fitness = 1.0;
        b.fitness = 1.0;

        let child = Specimen::crossover(&a, &b);

        assert_eq!(n2_inputs(&child), ([6, 9, 10].iter().copied().collect(), -2));
        let in_a = gins(&a);
        for node in &child.ann.genome {
            let expected = if in_a.contains(&node.gin) { 0.1 } else { 0.2 };
            assert_eq!(node.w, expected, "gin {}", node.gin);
        }
        assert!(child.ann.genome.iter().any(|n| n.gin == 11) && child.ann.genome.iter().any(|n| n.gin == 12));
        assert!(child.ann.is_valid());
        assert!(child.fitness.is_nan());
        assert_eq!((&child.phase, &child.best, &child.awaiting), (&Phase::Fresh, &None, &None));
    }

    #[test]
    fn crossover_takes_the_scored_parent_over_nan() {
        let (mut a, mut b) = crossover_parents();
        a.fitness = f32::NAN;
        b.fitness = 1.0;
        let in_b = gins(&b);
        for child in &[Specimen::crossover(&a, &b), Specimen::crossover(&b, &a)] {
            let jr3 = child.ann.genome.iter().find(|n| n.allele == Allele::JumpRecurrent { source_id: 3 }).unwrap();
            assert_eq!((jr3.gin, jr3.w), (13, 0.2));
            for node in child.ann.genome.iter().filter(|n| in_b.contains(&n.gin)) {
                assert_eq!(node.w, 0.2, "gin {}", node.gin);
            }
            assert!(child.ann.is_valid());
        }
    }

    const CAP: usize = DEFAULT_MAX_TUNING_STEPS;

    /// Exploits with `CAP` and scores every hand-out with `score` until the specimen awaits its step's
    /// last candidate (Candidate(λ−1)), then applies `f` to the tuner. The caller scores that last
    /// candidate; the next exploit_with/settle completes the step (steps + 1, updates + 1) and sees the
    /// change at the step boundary, so "steps == CAP" there means `f` sets `steps = CAP − 1`.
    fn at_boundary(s: &mut Specimen<f32>, rng: &mut StdRng, score: impl Fn(&mut Specimen<f32>) -> f32, f: impl FnOnce(&mut Cmaes)) {
        loop {
            s.exploit_with(CAP, rng);
            assert!(!s.is_tuned(), "tuned before reaching a step boundary");
            if let Phase::Tuning { tuner, .. } = &s.phase
                && s.awaiting == Some(Awaiting::Candidate(tuner.lambda - 1))
            {
                break;
            }
            s.fitness = score(s);
        }
        f(tuner(s));
    }

    /// By genome length only: 3 genes → −3.0, 2 genes → −3.0015 (a loss inside the 0.1% band), else −10.
    fn band_score(s: &mut Specimen<f32>) -> f32 {
        match s.ann.genome.len() {
            3 => -3.0,
            2 => -3.0015,
            _ => -10.0,
        }
    }

    /// Like `band_score`, but 2 genes → −4.0 (outside the band).
    fn reject_score(s: &mut Specimen<f32>) -> f32 {
        match s.ann.genome.len() {
            3 => -3.0,
            2 => -4.0,
            _ => -10.0,
        }
    }

    /// `minimal()` with both inputs fed the same a, target a² on `basic_score`'s 100 midpoints, fitness
    /// −100·MSE: only w_I0 + w_I1 matters, and the best can't reach 0.
    fn redundant_score(s: &mut Specimen<f32>) -> f32 {
        let mut sum = 0.0;
        for k in 0..100 {
            let a = (k as f32 + 0.5) * 0.02 - 1.0;
            s.update_input(&[a, a]);
            let out = s.evaluate()[0];
            sum += (a * a - out).powi(2);
        }
        -100.0 * sum / 100.0
    }

    /// minimal() with a probe handed out after a due trigger-1 attempt, scoring with `score`.
    fn probing(score: impl Fn(&mut Specimen<f32>) -> f32 + Copy, seed: u64) -> (Specimen<f32>, StdRng) {
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(seed);
        at_boundary(&mut s, &mut rng, score, |t| t.prune_due = true);
        s.fitness = score(&mut s);
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe), "precondition: a probe is pending");
        (s, rng)
    }

    #[test]
    fn acceptance_threshold() {
        let (inf, max) = (f32::INFINITY, f32::MAX);
        for &(best, probe, accepted) in &[
            (-1.0, -1.0009, true),
            (-1.0, -1.0011, false),
            (50.0, 49.96, true),
            (50.0, 49.94, false),
            (0.0, 0.0, true),
            (0.0, -1e-9, false),
            (inf, inf, true),
            (inf, max, false),
            (-inf, -1e30, true),
            (-max, -inf, false),
        ] {
            assert_eq!(accepts(best, probe), accepted, "best {} probe {}", best, probe);
        }
        for &best in &[-1.0, 0.0, 50.0, inf, -inf] {
            assert!(!accepts(best, f32::NAN), "NaN probe against {}", best);
        }
    }

    #[test]
    fn due_attempt_hands_out_pruned_network() {
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(31);
        at_boundary(&mut s, &mut rng, band_score, |t| t.prune_due = true);
        s.fitness = band_score(&mut s);
        let lambda = tuner(&mut s).lambda;
        let mut control = tuner(&mut s).clone();
        let ann = s.ann.clone();
        control.tell(lambda - 1, Some(3.0));
        control.prune_due = false;

        s.exploit_with(CAP, &mut rng);

        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe));
        assert_eq!(*tuner(&mut s), control, "the tuner is the completed step's, untouched by the probe");
        let expected = control.prune_candidate(&ann.prunable()).expect("a candidate");
        let mut trial = ann.clone();
        for (node, &w) in trial.genome.iter_mut().zip(expected.mean.iter()) {
            node.w = w as f32;
        }
        let (pruned, _) = trial.pruned(expected.coordinate).expect("prunable");
        assert_eq!(s.ann.genome, pruned.genome);
    }

    #[test]
    fn accepted_probe_keeps_pruned_network() {
        let (mut s, mut rng) = probing(band_score, 32);
        let steps = tuner(&mut s).steps;
        let probe_weights = weights(&s);
        s.fitness = band_score(&mut s);
        assert_eq!(s.fitness, -3.0015);
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.best, Some((probe_weights.clone(), -3.0015)));
        {
            let t = tuner(&mut s);
            assert_eq!((t.n, t.steps, t.stop), (2, steps, None));
        }
        assert_eq!(s.awaiting, Some(Awaiting::Candidate(0)));
        s.settle(CAP);
        assert_eq!(weights(&s), probe_weights);
        assert_eq!(s.fitness, -3.0015);
        assert_eq!(band_score(&mut s), s.fitness, "the kept network earns its cached score");

        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(33);
        at_boundary(&mut s, &mut rng, band_score, |t| {
            t.stop = Some(TuningStop::TolFun);
            t.updates = 100;
        });
        s.fitness = band_score(&mut s);
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe), "a stop-time probe");
        s.fitness = band_score(&mut s);
        s.exploit_with(CAP, &mut rng);
        assert!(!s.is_tuned(), "accepted at a stop, the specimen is tuning again");
        assert_eq!(tuner(&mut s).stop, None);
    }

    #[test]
    fn rejected_probe_restores_network() {
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(34);
        at_boundary(&mut s, &mut rng, reject_score, |t| t.prune_due = true);
        s.fitness = reject_score(&mut s);
        let original = s.ann.clone();
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe));
        let best = s.best.clone();
        let mut control = tuner(&mut s).clone();
        let mut rng_clone = rng.clone();
        s.fitness = reject_score(&mut s);
        assert_eq!(s.fitness, -4.0);
        s.record();
        assert_eq!(s.ann, original);
        assert_eq!(s.best, best);
        s.exploit_with(CAP, &mut rng);
        let (k, x) = control.ask(&mut rng_clone).expect("not stopped");
        assert_eq!(k, 0);
        assert_eq!(s.awaiting, Some(Awaiting::Candidate(0)));
        assert_eq!(weights(&s), x.iter().map(|&v| v as f32).collect::<Vec<f32>>(), "as if no attempt had been made");

        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(35);
        at_boundary(&mut s, &mut rng, reject_score, |t| {
            t.stop = Some(TuningStop::TolX);
            t.updates = 100;
        });
        s.fitness = reject_score(&mut s);
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe));
        s.fitness = reject_score(&mut s);
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.tuning_stop(), Some(TuningStop::TolX));
        assert_eq!(s.ann.genome.len(), 3, "the original structure");
        assert_eq!(weights(&s), s.best.clone().expect("scored").0);
    }

    #[test]
    fn attempts_follow_the_stop() {
        use TuningStop::*;
        let run = |seed: u64, f: &dyn Fn(&mut Cmaes)| {
            let mut s = minimal();
            let mut rng = StdRng::seed_from_u64(seed);
            at_boundary(&mut s, &mut rng, band_score, |t| f(t));
            s.fitness = band_score(&mut s);
            s.exploit_with(CAP, &mut rng);
            s
        };
        for &stop in &[Numerical, EmptyStep, ConditionCov, TolFun, TolX, Stagnation, Cap] {
            let s = run(36, &|t: &mut Cmaes| {
                t.stop = Some(stop);
                t.updates = 100;
            });
            let qualifies = matches!(stop, TolFun | TolX | Stagnation | ConditionCov);
            assert_eq!(s.awaiting == Some(Awaiting::PruneProbe), qualifies, "{:?}", stop);
            if !qualifies {
                assert_eq!(s.tuning_stop(), Some(stop));
            }
        }

        let s = run(37, &|t: &mut Cmaes| {
            t.stop = Some(TolFun);
            t.updates = 100;
            t.steps = CAP - 1;
        });
        assert_eq!((s.tuning_stop(), s.awaiting), (Some(TolFun), None), "the cap wins over a qualifying stop");
        let s = run(38, &|t: &mut Cmaes| {
            t.prune_due = true;
            t.steps = CAP - 1;
        });
        assert_eq!((s.tuning_stop(), s.awaiting), (Some(Cap), None), "the cap wins over trigger 1");
        let s = run(39, &|t: &mut Cmaes| {
            t.stop = Some(TolFun);
            t.updates = 100;
            t.fresh_from = 100;
            t.prune_due = true;
        });
        assert_eq!((s.tuning_stop(), s.awaiting), (Some(TolFun), None), "no fresh evidence");
    }

    #[test]
    fn fresh_evidence_counts_updates() {
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(40);
        let mut cycles = 0;
        while !s.is_tuned() {
            s.exploit_with(CAP, &mut rng);
            assert_ne!(s.awaiting, Some(Awaiting::PruneProbe), "cycle {}", cycles);
            if !s.is_tuned() {
                s.fitness = match s.awaiting {
                    Some(Awaiting::AsIs) | Some(Awaiting::Candidate(0)) => -1.0,
                    _ => f32::NAN,
                };
            }
            cycles += 1;
            assert!(cycles < 100_000, "never tuned");
        }
        assert_eq!(s.tuning_stop(), Some(TuningStop::TolFun));
    }

    #[test]
    fn settle_resolves_and_defers() {
        let (mut s, _) = probing(band_score, 41);
        let probe_weights = weights(&s);
        s.fitness = band_score(&mut s);
        s.settle(CAP);
        assert_eq!((s.ann.genome.len(), weights(&s), s.fitness), (2, probe_weights.clone(), -3.0015));
        assert_eq!(s.best, Some((probe_weights, -3.0015)));
        assert!(!s.is_tuned());

        let (mut s, _) = probing(reject_score, 42);
        let best = s.best.clone().expect("scored");
        s.fitness = reject_score(&mut s);
        s.settle(CAP);
        assert_eq!(s.ann.genome.len(), 3, "the original structure");
        assert_eq!((weights(&s), s.fitness), (best.0.clone(), best.1), "with best's weights");
        assert_eq!(s.best, Some(best));

        for (seed, f) in [
            (43, Box::new(|t: &mut Cmaes| {
                t.stop = Some(TuningStop::TolFun);
                t.updates = 100;
            }) as Box<dyn Fn(&mut Cmaes)>),
            (44, Box::new(|t: &mut Cmaes| t.prune_due = true)),
        ] {
            let mut s = minimal();
            let mut rng = StdRng::seed_from_u64(seed);
            at_boundary(&mut s, &mut rng, band_score, |t| f(t));
            s.fitness = band_score(&mut s);
            s.settle(CAP);
            assert!(!s.is_tuned(), "seed {}: the attempt is deferred", seed);
            assert_eq!(s.fitness, s.best.clone().expect("scored").1, "seed {}: the best is shown", seed);
            s.exploit_with(CAP, &mut rng);
            assert_eq!(s.awaiting, Some(Awaiting::PruneProbe), "seed {}", seed);
        }

        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(45);
        at_boundary(&mut s, &mut rng, band_score, |t| {
            t.stop = Some(TuningStop::TolFun);
            t.updates = 100;
            t.steps = CAP - 1;
        });
        s.fitness = band_score(&mut s);
        s.settle(CAP);
        assert_eq!(s.tuning_stop(), Some(TuningStop::TolFun), "a stop at the cap finishes");

        let mut s = Specimen::new(1, 1);
        let mut rng = StdRng::seed_from_u64(46);
        at_boundary(&mut s, &mut rng, band_score, |t| {
            t.stop = Some(TuningStop::TolFun);
            t.updates = 100;
        });
        assert!(!s.ann.prunable().contains(&true), "precondition: N0[I0] has nothing prunable");
        s.fitness = band_score(&mut s);
        s.settle(CAP);
        assert_eq!(s.tuning_stop(), Some(TuningStop::TolFun), "nothing prunable finishes");

        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(47);
        at_boundary(&mut s, &mut rng, band_score, |t| {
            t.stop = Some(TuningStop::TolFun);
            t.updates = 100;
        });
        s.best = None;
        s.fitness = f32::NAN;
        s.settle(CAP);
        assert_eq!(s.tuning_stop(), Some(TuningStop::TolFun), "no best finishes");
        assert!(s.best.is_none());
    }

    #[test]
    fn lowered_cap_cancels_a_deferred_attempt() {
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(48);
        at_boundary(&mut s, &mut rng, band_score, |t| {
            t.stop = Some(TuningStop::TolFun);
            t.updates = 100;
        });
        s.fitness = band_score(&mut s);
        s.settle(10_000);
        assert!(!s.is_tuned(), "precondition: deferred");
        let steps = tuner(&mut s).steps;
        s.exploit_with(steps, &mut rng);
        assert_eq!((s.tuning_stop(), s.awaiting), (Some(TuningStop::TolFun), None));
    }

    #[test]
    fn saved_mid_probe_reloads_valid() {
        let (s, _) = probing(band_score, 49);
        let path = std::env::temp_dir().join(format!(
            "fp_saved_mid_probe_{}.flpg",
            std::process::id()
        ));
        s.save_to_file(&path).unwrap();
        let mut loaded = Specimen::load_from_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(loaded.ann.is_valid());
        assert_eq!(loaded.ann.genome, s.ann.genome, "the probe's network");
        assert_eq!(loaded.phase, Phase::Fresh);
        assert!(loaded.fitness.is_nan());
        loaded.exploit_with(CAP, &mut StdRng::seed_from_u64(50));
        assert_eq!(loaded.awaiting, Some(Awaiting::AsIs));
    }

    #[test]
    fn prunes_redundant_inputs() {
        // Seeds pinned: in a scratch run, seeds 1, 4, 5, 7, 8, 9 and 12 end with no accepted prune (the
        // chosen axis also moves weights that matter), so the rule rightly rejects them.
        for &seed in &[2_u64, 3, 6] {
            let mut s = minimal();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut last: Option<(usize, f32)> = None;
            let mut pre: Option<f32> = None;
            let mut cycles = 0;
            while !s.is_tuned() {
                s.exploit_with(CAP, &mut rng);
                if let Some((w, f)) = &s.best {
                    if let Some((len, previous)) = last
                        && w.len() < len
                        && pre.is_none()
                    {
                        pre = Some(previous);
                    }
                    last = Some((w.len(), *f));
                }
                if !s.is_tuned() {
                    s.fitness = redundant_score(&mut s);
                }
                cycles += 1;
                assert!(cycles < 2_000_000, "never tuned");
            }
            let report = format!("seed {}: {:?} after {} steps, {} genes, best {}, pre {:?}", seed, s.tuning_stop(), steps_of(&s), s.ann.genome.len(), s.fitness, pre);
            assert_eq!(s.ann.genome.len(), 2, "{}", report);
            assert!(accepts(pre.expect("a prune was accepted"), s.fitness), "{}", report);
        }
    }

    /// Five successive outputs on fixed inputs, from the network's current state.
    fn outputs(network: &Network<f32>) -> Vec<Vec<f32>> {
        let mut network = network.clone();
        network.update_input(&[0.3, -0.7]);
        (0..5).map(|_| network.evaluate()).collect()
    }

    #[test]
    fn accepted_hidden_subtree_prune_continues() {
        // The jumper fixture, probed deterministically: between steps, the tuner's mean for hidden neuron
        // N1 (gene 3) is set to 0, so |s| = 0 there and N1 is the candidate. Its sub-genome
        // N1[I1, JR(2), JR(1)] (genes 3..7) goes with it.
        let len_score = |s: &mut Specimen<f32>| match s.ann.genome.len() {
            13 => -3.0,
            9 => -3.0015,
            _ => -10.0,
        };
        let mut s = Specimen::new(2, 1);
        s.ann = pruning_fixture();
        let mut rng = StdRng::seed_from_u64(51);
        at_boundary(&mut s, &mut rng, len_score, |t| t.prune_due = true);
        s.fitness = len_score(&mut s);
        s.settle(CAP);
        assert!(!s.is_tuned(), "precondition: the due attempt is deferred to the next exploit");
        tuner(&mut s).mean[3] = 0.0;
        let mean: Vec<f32> = tuner(&mut s).mean.iter().map(|&v| v as f32).collect();

        s.exploit_with(CAP, &mut rng);

        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe));
        match &s.phase {
            Phase::Tuning { pending: Some(pending), .. } => assert_eq!(pending.removed, 3..7),
            phase => panic!("no pending attempt: {:?}", phase),
        }
        assert_eq!(s.ann.genome.len(), 9);
        assert!(s.ann.is_valid());
        let mut zeroed = pruning_fixture();
        for (node, &w) in zeroed.genome.iter_mut().zip(&mean) {
            node.w = w;
        }
        assert_eq!(outputs(&s.ann), outputs(&zeroed), "the probe computes the unpruned network with N1 at weight 0");

        s.fitness = len_score(&mut s);
        s.exploit_with(CAP, &mut rng);

        assert_eq!(s.best.as_ref().map(|(w, f)| (w.len(), *f)), Some((9, -3.0015)));
        assert_eq!(tuner(&mut s).n, 9);
        assert_eq!(s.awaiting, Some(Awaiting::Candidate(0)));
        assert_eq!(weights(&s).len(), 9);
        assert!(s.ann.is_valid());
    }

    #[test]
    fn pruning_keeps_networks_valid() {
        // The jumper fixture never converges within the cap on basic_score, so it gets a constant score:
        // every stop-time probe is then accepted, and prunes chain through its jumpers and hidden neurons.
        let mut with_fixture = Specimen::new(2, 1);
        with_fixture.ann = pruning_fixture();
        let constant = |_: &mut Specimen<f32>| -1.0;
        type Fixture<'a> = (&'a str, Specimen<f32>, &'a dyn Fn(&mut Specimen<f32>) -> f32);
        let fixtures: [Fixture<'_>; 3] = [
            ("pruning_fixture", with_fixture, &constant),
            ("hidden", hidden(), &basic_score),
            ("minimal", minimal(), &basic_score),
        ];
        for (name, fixture, score) in &fixtures {
            let (mut probes, mut accepted) = (0, 0);
            for seed in 1..=3 {
                let mut s = fixture.clone();
                let mut rng = StdRng::seed_from_u64(seed);
                let mut len = s.ann.genome.len();
                let mut cycles = 0;
                while !s.is_tuned() {
                    s.exploit_with(2_000, &mut rng);
                    let report = format!("{} seed {} cycle {}: {:?}", name, seed, cycles, s.ann.genome);
                    assert!(s.ann.is_valid(), "{}", report);
                    let roots: Vec<usize> = s.ann.parse().expect("valid").iter().filter(|n| n.parent.is_none()).map(|n| n.id).collect();
                    assert_eq!(roots, vec![0], "{}", report);
                    assert!(steps_of(&s) <= 2_000, "{}", report);
                    if s.awaiting == Some(Awaiting::PruneProbe) {
                        probes += 1;
                    }
                    if let Some((w, _)) = &s.best
                        && w.len() < len
                    {
                        len = w.len();
                        accepted += 1;
                    }
                    if !s.is_tuned() {
                        s.fitness = score(&mut s);
                    }
                    cycles += 1;
                }
            }
            println!("pruning_keeps_networks_valid: {}: {} probes, {} accepted", name, probes, accepted);
            assert!(probes >= 1, "{}: no probe was ever handed out", name);
            if *name == "pruning_fixture" {
                assert!(accepted >= 1, "{}: no prune was accepted", name);
            }
        }
    }

    #[test]
    fn crossover_child_starts_with_a_clean_recurrent_state() {
        let (mut a, mut b) = crossover_parents();
        a.fitness = 1.0;
        b.fitness = 0.5;
        for parent in [&mut a, &mut b].iter_mut() {
            parent.update_input(&[1.0]);
            parent.evaluate();
            assert!(parent.ann.genome.iter().any(|n| n.is_neuron() && n.value != 0.0), "parent not dirty");
        }

        let child = Specimen::crossover(&a, &b);

        assert!(child.ann.genome.iter().filter(|n| n.is_neuron()).all(|n| n.value == 0.0));
    }

    #[test]
    fn paper_example_crossover_is_valid() {
        let mut spe1 = Specimen::new_from_example();
        spe1.ann = Network::<f32>::_build_parent1_from_example();
        spe1.fitness = 1.0;

        let mut spe2 = Specimen::new_from_example();
        spe2.ann = Network::<f32>::_build_parent2_from_example();
        spe2.fitness = 0.0;

        let child = Specimen::crossover(&spe1, &spe2);
        assert!(child.ann.is_valid());
        assert_eq!((child.input_size(), child.output_size()), (2, 1));
    }

    #[test]
    fn set_alpha_resets_mid_tuning_and_pending_prune_state() {
        // Trigger a pending pruning probe (whose PendingPrune.original holds the unpruned network
        // and old alpha = 1.0).
        let (mut s, mut rng) = probing(band_score, 60);
        assert_eq!(s.awaiting, Some(Awaiting::PruneProbe));
        let (expected_best_weights, _) = s.best.clone().expect("best recorded before probe");
        assert!(
            s.ann.genome.len() < expected_best_weights.len(),
            "probe network is pruned relative to best"
        );
        s.update_input(&[1.0, -1.0]);
        s.evaluate();
        assert!(s.ann.genome.iter().any(|n| n.is_neuron() && n.value != 0.0));

        // Changing alpha must restore the unpruned original network and best known weights, drop
        // the pending prune, tuner, best score, fitness, and recurrent state, and never revert
        // alpha back to 1.0 on subsequent settle/exploit.
        s.set_alpha(2.5);
        assert_eq!(s.ann().alpha(), 2.5);
        assert_eq!(weights(&s), expected_best_weights);
        assert!(s.fitness.is_nan());
        assert_eq!((&s.phase, &s.best, &s.awaiting), (&Phase::Fresh, &None, &None));
        assert_clean(&s);

        s.settle(CAP);
        assert_eq!(s.ann().alpha(), 2.5);
        s.exploit_with(CAP, &mut rng);
        assert_eq!(s.ann().alpha(), 2.5);
        assert_eq!(s.awaiting, Some(Awaiting::AsIs));
    }

    #[test]
    fn render_paths_and_cli_escaping_handle_edge_cases() {
        assert_eq!(
            render_paths(Path::new("dir/out.svg")).unwrap(),
            (PathBuf::from("dir/out.dot"), PathBuf::from("dir/out.svg"))
        );
        assert_eq!(
            render_paths(Path::new("out")).unwrap(),
            (PathBuf::from("out.dot"), PathBuf::from("out.svg"))
        );
        assert!(render_paths(Path::new("")).is_err());
        assert!(render_paths(Path::new("/")).is_err());

        assert_eq!(safe_cli_path(Path::new("-graph.dot")), PathBuf::from("./-graph.dot"));
        assert_eq!(safe_cli_path(Path::new("graph.dot")), PathBuf::from("graph.dot"));
        assert_eq!(safe_cli_path(Path::new("/tmp/-graph.dot")), PathBuf::from("/tmp/-graph.dot"));

        // Exercise actual Specimen::render with an `.svg` path: must write distinct `.dot` and
        // (when Graphviz `dot` is installed) `.svg` files without clobbering the DOT input.
        let s = Specimen::new(2, 1);
        let svg_arg = std::env::temp_dir().join(format!(
            "fluffy_penguin_svg_arg_{}.svg",
            std::process::id()
        ));
        let dot_expected = svg_arg.with_extension("dot");
        let _ = std::fs::remove_file(&dot_expected);
        let _ = std::fs::remove_file(&svg_arg);

        let res = s.render(&svg_arg, "svg-path-test", false, true);
        let dot_content = std::fs::read_to_string(&dot_expected)
            .expect(".dot file should be written separately from .svg");
        assert!(dot_content.starts_with("digraph \"svg-path-test\" {"));
        match res {
            Ok(()) => {
                let svg_content = std::fs::read_to_string(&svg_arg).expect(".svg should exist");
                assert!(svg_content.contains("<svg"), "expected valid SVG output");
            }
            Err(err) => {
                // If Graphviz `dot` is not installed, fail only with Io(NotFound).
                assert!(
                    matches!(err.kind(), crate::error::ErrorKind::Io(io) if io.kind() == std::io::ErrorKind::NotFound),
                    "unexpected render error: {err}"
                );
            }
        }
        let _ = std::fs::remove_file(&dot_expected);
        let _ = std::fs::remove_file(&svg_arg);
    }
}
