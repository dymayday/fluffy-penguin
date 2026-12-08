use crate::cge::{Network, NEW_GENE_SIGMA};
use crate::genetic_algorithm::cmaes::{Cmaes, TuningStop};
use crate::genetic_algorithm::mutation::StructuralMutation;
use rand::{seq::SliceRandom, thread_rng, Rng};
use std::process;


/// A Specimen regroups all the attributes needed by the genetic algorithm of an individual.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Specimen<T> {
    pub input_size: usize,
    pub output_size: usize,
    /// The ANN.
    pub ann: Network<T>,
    /// Symbolizes how well an individual solves a problem.
    pub fitness: T,
    /// The best weights (every gene's `w`, genome order) with a real (non-NaN) score, and that
    /// score. Tuning state is never saved.
    #[serde(skip, default = "Option::default")]
    pub(crate) best: Option<(Vec<T>, T)>,
    #[serde(skip, default = "Phase::default")]
    pub(crate) phase: Phase<T>,
    /// The weight set in the genome that waits for its score.
    #[serde(skip, default = "Option::default")]
    pub(crate) awaiting: Option<Awaiting>,
}


/// Where a Specimen is in its weight tuning.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Phase<T> {
    /// Nothing handed out yet.
    Fresh,
    /// The as-built weights were handed out for scoring; they are the starting point.
    AsIs(Vec<T>),
    /// CMA-ES is tuning from `start`.
    Tuning { start: Vec<T>, tuner: Box<Cmaes> },
    /// Tuning ended (the tuner is dropped).
    Tuned { stop: TuningStop, steps: usize },
}

impl<T> Default for Phase<T> {
    fn default() -> Self {
        Phase::Fresh
    }
}


/// Which weight set waits for its score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Awaiting {
    AsIs,
    Candidate(usize),
}


impl Specimen<f32> {
    /// An unscored Specimen around `ann`, with no tuning state.
    fn fresh(input_size: usize, output_size: usize, ann: Network<f32>) -> Self {
        Specimen { input_size, output_size, ann, fitness: f32::NAN, best: None, phase: Phase::Fresh, awaiting: None }
    }

    pub fn new(input_size: usize, output_size: usize) -> Self {
        Specimen::fresh(input_size, output_size, Network::<f32>::new(input_size, output_size))
    }

    /// An unscored copy of this Specimen's network, without its tuning state (which can be
    /// megabytes of CMA-ES matrices).
    pub(crate) fn offspring_of(&self) -> Self {
        Specimen::fresh(self.input_size, self.output_size, self.ann.clone())
    }

    /// Build a Specimen from the example in our research papers.
    /// This corresponds to an ANN with 2 inputs and 1 output.
    pub fn new_from_example() -> Self {
        Specimen::fresh(1, 2, Network::<f32>::build_from_example())
    }

    /// Build the 2nd Specimen from the example in our research papers.
    /// This corresponds to an ANN with 2 inputs and 1 output aswell.
    pub fn _new_from_example_2() -> Self {
        Specimen::fresh(1, 2, Network::<f32>::_build_parent2_from_example())
    }

    /// Updates a Specimen's attibutes.
    pub fn update(&mut self) {
        self.ann.update();
    }

    /// Update the input vector.
    pub fn update_input(&mut self, input: &[f32]) {
        // assert_eq!(self.input_size.len(), input.len());
        self.ann.update_input(input);
    }

    /// Directly link to the ANN evaluation method.
    pub fn evaluate(&mut self) -> Vec<f32> {
        // pub fn evaluate(&mut self) -> Vec<f32> {
        self.ann
            .evaluate()
            .expect("Fail to evaluate this Individual.")
    }


    /// Whether this Specimen's weight tuning has ended.
    pub fn is_tuned(&self) -> bool {
        match self.phase {
            Phase::Tuned { .. } => true,
            _ => false,
        }
    }


    /// Why this Specimen's weight tuning ended, once it has.
    pub fn tuning_stop(&self) -> Option<TuningStop> {
        match self.phase {
            Phase::Tuned { stop, .. } => Some(stop),
            _ => None,
        }
    }


    /// One tuning cycle with a fresh random generator; see `exploit_with`.
    pub(crate) fn exploit(&mut self, max_steps: usize) {
        self.exploit_with(max_steps, &mut thread_rng());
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


    /// Records any pending score, then puts the best weights back (called by `evolve()`). A
    /// stopped tuner finishes; an interrupted step resumes at the next `exploit`.
    pub(crate) fn settle(&mut self) {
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
                    Some(stop) => self.finish(stop),
                    None => self.show_best(),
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
        let fitness = self.fitness;
        if !fitness.is_nan() && self.best.as_ref().map_or(true, |(_, best)| fitness > *best) {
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
        self.phase = Phase::Tuning { start, tuner: Box::new(Cmaes::new(&mean, &stds)) };
    }


    /// Hands out the tuner's next candidate, or finishes: a rule that fired wins over the cap.
    fn next_candidate<R: Rng>(&mut self, max_steps: usize, rng: &mut R) {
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


    /// Applies exactly one structural operator, drawn uniformly among those that apply, and
    /// returns the updated `(gin, nn_id)` counters. The Specimen is then unscored and its tuning
    /// state is reset.
    ///
    /// The network must be valid, `gin` at least every gin in it and `nn_id` above every Neuron id.
    pub fn structural_mutation(&mut self, gin: usize, nn_id: usize) -> (usize, usize) {
        use StructuralMutation::*;
        let mut operators = [AddSubNetwork, RemoveSubNetwork, AddConnection, RemoveConnection, AddBias];
        operators.shuffle(&mut thread_rng());
        for operator in operators.iter() {
            let applied = match operator {
                AddSubNetwork => self.ann.add_subnetwork(gin, nn_id),
                RemoveSubNetwork => self.ann.remove_subnetwork().then(|| (gin, nn_id)),
                AddConnection => self.ann.add_connection(gin).map(|g| (g, nn_id)),
                RemoveConnection => self.ann.remove_connection().then(|| (gin, nn_id)),
                AddBias => self.ann.add_bias(gin).map(|g| (g, nn_id)),
            };
            if let Some(counters) = applied {
                self.fitness = f32::NAN;
                self.best = None;
                self.phase = Phase::Fresh;
                self.awaiting = None;
                return counters;
            }
        }
        panic!("no structural operator applies: invalid network or stale nn_id");
    }


    /// Returns the offspring of two Specimens: the union of their structures, with the fitter
    /// parent's genes on conflicts. The child is unscored, with no tuning state.
    ///
    /// # Panics
    ///
    /// Like `Network::crossover`: if a parent's genome doesn't parse, or if the parents' outputs
    /// differ.
    pub fn crossover(father: &Specimen<f32>, mother: &Specimen<f32>) -> Specimen<f32> {
        let ann = Network::crossover(&father.ann, &mother.ann, father.fitness, mother.fitness);
        Specimen::fresh(father.input_size, father.output_size, ann)
    }


    /// Render the Specimen artificial neural network to a dot and svg file.
    pub fn render(
        &self,
        file_name: &str,
        graph_name: &str,
        print_jumper: bool,
        print_weights: bool,
    ) -> Option<process::Output> {
        let file_name_svg: &str = &String::from(file_name).replace(".dot", ".svg");
        self.ann
            .render_to_dot(file_name, graph_name, print_jumper, print_weights)
            .expect("Fail to render ANN to dot file.");

        let cmd_output = process::Command::new("dot")
            .arg(file_name)
            .arg("-Tsvg")
            .arg("-o")
            .arg(file_name_svg)
            .output()
            .unwrap_or_else(|_| panic!("Fail to render Specimen to dot/svg file: {}", file_name));
        // .unwrap_or_else(|e| panic!("failed to execute process: {}", e));
        Some(cmd_output)
    }


    /// Dump a Specimen into a file using 'Bincode' serialization.
    /// https://github.com/TyOverby/bincode
    pub fn save_to_file(&self, file_name: &str) {
        use crate::utils::create_parent_directory;
        use bincode::serialize_into;
        use std::fs::File;
        use std::io::BufWriter;


        create_parent_directory(file_name)
            .unwrap_or_else(|_| panic!("Fail to create the directory tree of: '{:?}'", file_name));
        let stream = BufWriter::new(
            File::create(file_name)
                .unwrap_or_else(|_| panic!("Fail to create file: '{:?}'", file_name)),
        );


        serialize_into(stream, &self).expect("Fail to serialize a Specimen into Bincode file.");
    }


    /// Load a Specimen from a Bincode file.
    /// https://github.com/TyOverby/bincode
    ///
    /// Tuning restarts from the saved weights and takes the saved `fitness` as their score. Set
    /// `fitness` to NaN first if that score isn't comparable with your scoring function: files
    /// written before CMA-ES tuning saved unscored specimens with a placeholder `0.0`.
    pub fn load_from_file(file_name: &str) -> Self {
        use bincode::deserialize_from;
        use std::fs::File;
        use std::io::BufReader;

        let stream = BufReader::new(
            File::open(file_name)
                .unwrap_or_else(|_| panic!("Fail to open file: '{:?}'", file_name)),
        );

        let specimen: Specimen<f32> =
            deserialize_from(stream).expect("Fail to deserialize a Specimen from Bincode file.");

        specimen
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cge::{Allele, Node, Source, TopologyKey};
    use std::collections::BTreeSet;

    use crate::cge::genes::{b, i, jr, n};
    use crate::genetic_algorithm::cmaes::TuningStop;
    use crate::genetic_algorithm::population::DEFAULT_MAX_TUNING_STEPS;
    use nalgebra::{DMatrix, DVector};
    use rand::rngs::StdRng;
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

    /// −Σ(w_i − t_i)², read straight from the genome.
    fn distance_score(t: &'static [f32]) -> impl Fn(&mut Specimen<f32>) -> f32 {
        move |s: &mut Specimen<f32>| -s.ann.genome.iter().zip(t).map(|(n, t)| (n.w - t).powi(2)).sum::<f32>()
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
        let mut s = minimal();
        let mut rng = StdRng::seed_from_u64(3);
        let (mut best, mut settled) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut cycle = 0;
        while !s.is_tuned() && cycle < 3_000 {
            s.exploit_with(DEFAULT_MAX_TUNING_STEPS, &mut rng);
            if !s.is_tuned() {
                s.fitness = basic_score(&mut s);
            }
            if let Some((_, f)) = &s.best {
                assert!(*f >= best, "best went from {} to {}", best, f);
                best = *f;
            }
            cycle += 1;
            if cycle % 25 == 0 {
                s.settle();
                assert!(s.fitness >= settled, "settled fitness went from {} to {}", settled, s.fitness);
                settled = s.fitness;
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
        s.settle();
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
            tune(&mut child, basic_score, DEFAULT_MAX_TUNING_STEPS, &mut rng);

            let (stop, steps) = (child.tuning_stop(), steps_of(&child));
            let report = format!("seed {}: {:?} after {} steps", seed, stop, steps);
            assert!(
                matches!(stop, Some(TuningStop::TolFun) | Some(TuningStop::TolX) | Some(TuningStop::Stagnation)),
                "{}",
                report
            );
            assert!(steps <= 3_000, "{}", report);
            // Sanity only: this holds by construction.
            assert!(child.fitness >= parent.fitness, "{}", report);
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
        s.settle();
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
        s.settle();
        assert_eq!(s.fitness, 1.0);
        assert_eq!(weights(&s), built);
        assert_eq!(s.phase, Phase::Fresh);
    }

    #[test]
    fn tuner_starts_isotropic() {
        let mut s = four_weights();
        let sigmas = [0.1, 0.003, f32::NAN, 1e9];
        for (node, &sigma) in s.ann.genome.iter_mut().zip(&sigmas) {
            node.sigma = sigma;
        }
        let mut rng = StdRng::seed_from_u64(11);
        s.fitness = -1.0;
        s.exploit_with(100, &mut rng);
        let s0 = f64::from(NEW_GENE_SIGMA);
        assert_eq!(tuner(&mut s).c, DMatrix::from_diagonal_element(4, 4, s0 * s0));
        tune(&mut s, distance_score(&TARGET), 100, &mut rng);
        let after: Vec<u32> = s.ann.genome.iter().map(|n| n.sigma.to_bits()).collect();
        let before: Vec<u32> = sigmas.iter().map(|v| v.to_bits()).collect();
        assert_eq!(after, before, "tuning never touches a gene's sigma");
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
    fn master_file_tunes() {
        let score = |s: &mut Specimen<f32>| {
            s.update_input(&[0.5, -0.25]);
            -(s.evaluate()[0] - 0.3).powi(2)
        };
        let mut s = Specimen::load_from_file("tests/fixtures/specimen_master.bc");
        // Master saved unscored specimens with fitness 0.0; score the loaded weights afresh.
        s.fitness = f32::NAN;
        let mut rng = StdRng::seed_from_u64(13);
        let mut first = None;
        let mut best = f32::NEG_INFINITY;
        while !s.is_tuned() {
            s.exploit_with(DEFAULT_MAX_TUNING_STEPS, &mut rng);
            if !s.is_tuned() {
                s.fitness = score(&mut s);
                first.get_or_insert(s.fitness);
            }
            if let Some((_, f)) = &s.best {
                assert!(*f >= best);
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
        let path = "/tmp/fluffy_penguin_reloaded_specimen.bc";
        s.save_to_file(path);
        let mut loaded = Specimen::load_from_file(path);
        std::fs::remove_file(path).unwrap();
        assert_eq!((&loaded.phase, &loaded.best), (&Phase::Fresh, &None));

        loaded.exploit_with(200, &mut rng);
        assert_eq!(loaded.best, Some((weights(&s), s.fitness)));
        let t = tuner(&mut loaded);
        assert_eq!(t.steps, 0);
        let mean: Vec<f64> = weights(&s).iter().map(|&w| f64::from(w)).collect();
        assert_eq!(t.mean.as_slice(), &mean[..]);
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
            .filter(|&id| parent_of(before, id).map_or(true, |p| !removed.contains(&p)))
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
        let parent = |mut genome: Vec<Node<f32>>, w: f32, sigma: f32| {
            for node in genome.iter_mut() {
                node.w = w;
                node.sigma = sigma;
            }
            let mut s = Specimen::new(1, 1);
            s.ann = Network::from_genome(genome, 1, 1);
            assert!(s.ann.is_valid());
            s
        };
        let a = parent(shared(9, 3), 0.1, 0.11);
        let mut b_genome = shared(13, 4);
        b_genome.extend(vec![n(4, 11, 1, 1), i(0, 12)]);
        let b = parent(b_genome, 0.2, 0.22);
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
            let expected = if in_a.contains(&node.gin) { (0.1, 0.11) } else { (0.2, 0.22) };
            assert_eq!((node.w, node.sigma), expected, "gin {}", node.gin);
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
            assert_eq!((jr3.gin, jr3.w, jr3.sigma), (13, 0.2, 0.22));
            for node in child.ann.genome.iter().filter(|n| in_b.contains(&n.gin)) {
                assert_eq!((node.w, node.sigma), (0.2, 0.22), "gin {}", node.gin);
            }
            assert!(child.ann.is_valid());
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
}
