//! A population of Specimens, evolved with EANT2's structure search.

use crate::cge::{Allele, TopologyKey};
use crate::error::{ErrorKind, GenError, GenResult, render_error, serialization_error};
use crate::genetic_algorithm::individual::Specimen;
use rand::rngs::Xoshiro256PlusPlus;
use rand::{RngExt, SeedableRng, seq::IndexedRandom, seq::index};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};

/// The number of concurrent worker threads used during SVG export.
const EXPORT_CPU_COUNT: usize = 4;
/// Default probability that a child is the crossover of two seeds rather than a mutated seed.
const DEFAULT_CROSSOVER_RATE: f32 = 0.5;
/// Attempts at a child with a new structure, then as many mutation-only attempts, before the
/// last one is kept anyway.
const CHILD_TRIES: usize = 10;
/// Default cap on a specimen's CMA-ES steps (the 2008 EANT2 chapter's "few fevals" setting).
pub(crate) const DEFAULT_MAX_TUNING_STEPS: usize = 10_000;

fn random_rng() -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::from_rng(&mut rand::rng())
}

/// A population of [`Specimen`]s evolved with EANT2's structure search and CMA-ES weight tuning.
///
/// # Examples
///
/// ```
/// use fluffy_penguin::genetic_algorithm::Population;
///
/// let mut pop = Population::with_seed(4, 2, 1, 42);
/// pop.set_max_tuning_steps(2);
///
/// while !pop.is_tuned() {
///     pop.exploitation();
///     for specimen in pop.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
///         specimen.update_input(&[1.0, -0.5]);
///         let out = specimen.evaluate()[0];
///         specimen.fitness = -(out - 0.5).powi(2);
///     }
/// }
/// pop.evolve();
/// assert_eq!(pop.generation(), 1);
/// ```
#[derive(Clone, Debug)]
pub struct Population<T> {
    pub(crate) species: Vec<Specimen<T>>,
    pub(crate) generation_counter: usize,
    /// The largest Global Innovation Number in use.
    pub(crate) gin: usize,
    /// The unique ID of the next new Neuron added to the linear genome by structural mutation.
    pub(crate) nn_id: usize,
    /// The maximum number of seeds `evolve()` keeps.
    pub(crate) lambda: usize,
    /// Probability that a child comes from crossover.
    pub(crate) crossover_rate: f32,
    /// Cap on each specimen's CMA-ES steps.
    pub(crate) max_tuning_steps: usize,
    /// Internal PRNG driving initialization, CMA-ES draws, mutation, and crossover.
    rng: Xoshiro256PlusPlus,
}

impl<T> Population<T> {
    /// Returns a read-only slice of the specimens in this population.
    pub fn species(&self) -> &[Specimen<T>] {
        &self.species
    }

    /// Returns a mutable slice of the specimens in this population for in-place scoring (including
    /// parallel scoring via `rayon::par_iter_mut`).
    ///
    /// # Invariant
    ///
    /// Score specimens in place rather than replacing elements with specimens from a different
    /// population or incompatible dimensions. Swapping in an incompatible specimen will disable
    /// crossover with incompatible mates and cause [`save_to_file`](Population::save_to_file) to
    /// fail validation with [`ErrorKind::Serialization`].
    pub fn species_mut(&mut self) -> &mut [Specimen<T>] {
        &mut self.species
    }

    /// Returns the number of completed [`evolve`](Population::evolve) generations.
    pub fn generation(&self) -> usize {
        self.generation_counter
    }
}

impl Population<f32> {
    /// Creates a population of minimal networks (one neuron per output, connected to every input)
    /// using an entropy-seeded internal RNG.
    ///
    /// # Panics
    ///
    /// Panics if `population_size < 2`, `input_size == 0`, or `output_size == 0`.
    pub fn new(population_size: usize, input_size: usize, output_size: usize) -> Self {
        Population::new_with_rng(population_size, input_size, output_size, random_rng())
    }

    /// Creates a population of minimal networks with a deterministic PRNG seeded from `seed`.
    ///
    /// Initial weights, CMA-ES tuning draws, crossover decisions, and structural mutations all
    /// draw from this RNG. Runs are bit-for-bit reproducible for the same crate version, resolved
    /// `rand`/`rand_distr` versions, target architecture, and deterministic scoring sequence.
    ///
    /// # Panics
    ///
    /// Panics if `population_size < 2`, `input_size == 0`, or `output_size == 0`.
    pub fn with_seed(
        population_size: usize,
        input_size: usize,
        output_size: usize,
        seed: u64,
    ) -> Self {
        Population::new_with_rng(
            population_size,
            input_size,
            output_size,
            Xoshiro256PlusPlus::seed_from_u64(seed),
        )
    }

    /// Re-seeds the population's internal PRNG for subsequent [`exploitation`](Self::exploitation)
    /// and [`evolve`](Self::evolve) calls (for example, after [`load_from_file`](Self::load_from_file)).
    pub fn set_seed(&mut self, seed: u64) -> &mut Self {
        self.rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        self
    }

    fn new_with_rng(
        population_size: usize,
        input_size: usize,
        output_size: usize,
        mut rng: Xoshiro256PlusPlus,
    ) -> Self {
        assert!(population_size >= 2, "population size should be >= 2.");
        assert!(input_size >= 1, "input size should be >= 1.");
        assert!(output_size >= 1, "output size should be >= 1.");
        let species = (0..population_size)
            .map(|_| Specimen::new_with_rng(input_size, output_size, &mut rng))
            .collect();
        Population::from_species(species, rng)
    }

    /// New population of only specimen from the paper example.
    #[cfg(test)]
    pub(crate) fn new_from_example(population_size: usize) -> Self {
        assert!(population_size >= 2, "population size should be >= 2.");
        Population::from_species(
            (0..population_size)
                .map(|_| Specimen::new_from_example())
                .collect(),
            random_rng(),
        )
    }

    fn from_species(species: Vec<Specimen<f32>>, rng: Xoshiro256PlusPlus) -> Self {
        let lambda = species.len() / 2;
        let mut population = Population {
            species,
            generation_counter: 0,
            gin: 0,
            nn_id: 0,
            lambda,
            crossover_rate: DEFAULT_CROSSOVER_RATE,
            max_tuning_steps: DEFAULT_MAX_TUNING_STEPS,
            rng,
        };
        population.reset_counters();
        population
    }

    /// Crate-private constructor used by [`crate::serialization::load_population`].
    pub(crate) fn from_parts(
        species: Vec<Specimen<f32>>,
        generation_counter: usize,
        gin: usize,
        nn_id: usize,
        lambda: usize,
        crossover_rate: f32,
        max_tuning_steps: usize,
    ) -> Self {
        Population {
            species,
            generation_counter,
            gin,
            nn_id,
            lambda,
            crossover_rate,
            max_tuning_steps,
            rng: random_rng(),
        }
    }

    /// Computes `(max_gin, next_nn_id)` across every gene currently in `self.species`.
    fn scanned_counters(&self) -> (usize, usize) {
        let genes = || self.species.iter().flat_map(|s| s.ann.genome.iter());
        let gin = genes().map(|n| n.gin).max().unwrap_or(0);
        let nn_id = genes()
            .filter_map(|n| match n.allele {
                Allele::Neuron { id } => Some(id.saturating_add(1)),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        (gin, nn_id)
    }

    /// Sets the counters from the genomes: the largest gin, and the largest Neuron id + 1.
    fn reset_counters(&mut self) {
        let (gin, nn_id) = self.scanned_counters();
        self.gin = gin;
        self.nn_id = nn_id;
    }

    /// Ensures `self.gin` and `self.nn_id` stay at or above every live gene in `self.species`
    /// without ever moving backwards.
    fn sync_counters(&mut self) {
        let (gin, nn_id) = self.scanned_counters();
        self.gin = self.gin.max(gin);
        self.nn_id = self.nn_id.max(nn_id);
    }

    /// Sets the maximum number of seeds `evolve()` keeps. It defaults to half the population.
    ///
    /// # Panics
    ///
    /// Panics if `lambda == 0`.
    pub fn set_lambda(&mut self, lambda: usize) -> &mut Self {
        assert!(lambda >= 1, "lambda should be >= 1.");
        self.lambda = lambda;
        self
    }

    /// Sets the probability that a child is the crossover of two seeds; `0.0` turns crossover off.
    ///
    /// # Panics
    ///
    /// Panics if `rate` is outside `[0.0, 1.0]` or is NaN.
    pub fn set_crossover_rate(&mut self, rate: f32) -> &mut Self {
        assert!((0.0..=1.0).contains(&rate), "crossover rate should be in [0, 1].");
        self.crossover_rate = rate;
        self
    }

    /// One CMA-ES tuning cycle per specimen: records the score of the weights it handed out last,
    /// then hands out the next weights to try (fitness NaN) or finishes. Score every specimen that
    /// isn't tuned after each call, with scores that stay comparable from one call to the next.
    pub fn exploitation(&mut self) {
        let cap = self.max_tuning_steps;
        let rng = &mut self.rng;
        for specimen in &mut self.species {
            specimen.exploit_with(cap, rng);
        }
    }

    /// Whether every specimen's weight tuning has ended: the moment to call `evolve()`.
    pub fn is_tuned(&self) -> bool {
        self.species.iter().all(Specimen::is_tuned)
    }

    /// Sets the cap on each specimen's CMA-ES steps (default 10,000). Lowering it takes effect at
    /// the next `exploitation()`; raising it doesn't restart finished tuning.
    ///
    /// # Panics
    ///
    /// Panics if `steps == 0`.
    pub fn set_max_tuning_steps(&mut self, steps: usize) -> &mut Self {
        assert!(steps >= 1, "max tuning steps should be >= 1.");
        self.max_tuning_steps = steps;
        self
    }

    /// EANT2's structure step, meant to run once `is_tuned()`. Settles every specimen (records any
    /// pending score and puts its best weights back), keeps up to `lambda` seeds (best fitness
    /// first, then the shortest genome; at most 1 copy of a structure and 2 similar ones), and
    /// refills the population with unscored children one structural change away from a seed.
    /// Seeds keep their tuning state; children start fresh. Does nothing but settle when fewer
    /// than 2 specimens exist or none is scored.
    pub fn evolve(&mut self) {
        let cap = self.max_tuning_steps;
        self.species.iter_mut().for_each(|s| s.settle(cap));
        let size = self.species.len();
        if size < 2 || self.species.iter().all(|s| s.fitness.is_nan()) {
            return;
        }

        // Resync counters after settle() (so any rejected pruning probe has already restored its
        // original hidden neurons and GINs) and before generating children.
        self.sync_counters();

        // Seeds are moved out, not cloned: their tuning state can be megabytes.
        let picked = Population::select_seeds(&self.species, self.lambda.min(size - 1));
        let mut pool: Vec<Option<Specimen<f32>>> =
            std::mem::take(&mut self.species).into_iter().map(Some).collect();
        let seeds: Vec<Specimen<f32>> = picked
            .into_iter()
            .map(|k| pool[k].take().expect("a seed is picked once"))
            .collect();
        let mut structures: HashSet<TopologyKey> =
            seeds.iter().map(|s| s.ann.topology_key()).collect();
        let mut children: Vec<Specimen<f32>> = Vec::with_capacity(size - seeds.len());
        let max_tries = self.child_try_limit(seeds.len());
        while seeds.len() + children.len() < size {
            let mut child = self.make_child(&seeds, self.crossover_rate);
            let mut key = child.ann.topology_key();
            for attempt in 1..max_tries {
                if !structures.contains(&key) {
                    break;
                }
                // Crossovers of the same seeds can keep rebuilding one union: after CHILD_TRIES
                // duplicates, only mutations are tried.
                let crossover_rate = if attempt < CHILD_TRIES {
                    self.crossover_rate
                } else {
                    0.0
                };
                child = self.make_child(&seeds, crossover_rate);
                key = child.ann.topology_key();
            }
            structures.insert(key);
            children.push(child);
        }

        self.species = seeds.into_iter().chain(children).collect();
        self.generation_counter = self.generation_counter.saturating_add(1);
    }


    /// The indices of the seeds, best first. Only scored specimens are ranked: fitness descending,
    /// then shorter genome, then current order. A specimen is skipped if a seed already has its
    /// structure, or if 2 seeds are already similar to it.
    fn select_seeds(species: &[Specimen<f32>], max: usize) -> Vec<usize> {
        let mut ranked: Vec<usize> = (0..species.len()).filter(|&k| !species[k].fitness.is_nan()).collect();
        ranked.sort_by(|&a, &b| {
            species[b]
                .fitness
                .partial_cmp(&species[a].fitness)
                .expect("NaN is filtered out")
                .then(species[a].ann.genome.len().cmp(&species[b].ann.genome.len()))
        });

        let mut seeds: Vec<(usize, TopologyKey)> = Vec::with_capacity(max);
        for k in ranked {
            if seeds.len() == max {
                break;
            }
            let key = species[k].ann.topology_key();
            let copy = seeds.iter().any(|(_, seed)| *seed == key);
            let similar = seeds.iter().filter(|(_, seed)| seed.is_similar(&key)).count();
            if !copy && similar < 2 {
                seeds.push((k, key));
            }
        }
        seeds.into_iter().map(|(k, _)| k).collect()
    }


    /// The crossover of `a` and `b`, unless the parents are incompatible (mismatched dimensions,
    /// root GINs, or innovation history) or the child is invalid or grew more than one structural
    /// change could have (one sub-network: `1 + input count` genes) beyond its longer parent.
    fn crossover_child(a: &Specimen<f32>, b: &Specimen<f32>) -> Option<Specimen<f32>> {
        if !crate::serialization::parents_compatible_for_crossover(&a.ann, &b.ann) {
            return None;
        }
        let child = Specimen::crossover(a, b);
        let limit = a.ann.genome.len().max(b.ann.genome.len()) + 1 + a.ann.input_map.len();
        if child.ann.genome.len() <= limit && child.ann.is_valid() {
            Some(child)
        } else {
            None
        }
    }


    /// Maximum attempts to draw a non-duplicate child. The extra mutation-only phase only runs
    /// when crossover can actually happen (`crossover_rate > 0` and at least two seeds).
    fn child_try_limit(&self, seed_count: usize) -> usize {
        if self.crossover_rate > 0.0 && seed_count >= 2 {
            2 * CHILD_TRIES
        } else {
            CHILD_TRIES
        }
    }


    /// A child of the seeds: a crossover of two of them with probability `crossover_rate`,
    /// otherwise (or if that crossover is rejected) one seed with one structural mutation.
    /// Falls back to an unmutated offspring copy if counters are exhausted.
    fn make_child(&mut self, seeds: &[Specimen<f32>], crossover_rate: f32) -> Specimen<f32> {
        if seeds.len() >= 2 && self.rng.random_bool(f64::from(crossover_rate)) {
            let pair = index::sample(&mut self.rng, seeds.len(), 2);
            if let Some(child) =
                Population::crossover_child(&seeds[pair.index(0)], &seeds[pair.index(1)])
            {
                return child;
            }
        }
        let mut child = seeds
            .choose(&mut self.rng)
            .expect("evolve keeps at least one seed")
            .offspring_of();
        // The counters move even if `evolve` redraws this child, so no gin or id is reused.
        if let Some((gin, nn_id)) = child.structural_mutation_with(self.gin, self.nn_id, &mut self.rng)
        {
            self.gin = gin;
            self.nn_id = nn_id;
        }
        child
    }


    /// Sort Specimen by their fitness value, ascending, unscored (NaN) first.
    pub fn sort_species_by_fitness(&mut self) {
        self.species.sort_by(|a, b| match (a.fitness.is_nan(), b.fitness.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => a.fitness.partial_cmp(&b.fitness).expect("not NaN"),
        });
    }


    /// Renders every specimen's network to Graphviz `.dot` and `.svg` files under `root_path`
    /// using up to 4 concurrent worker threads.
    ///
    /// Every worker thread is joined before returning; if any specimen fails to render, returns
    /// the first error in specimen index order annotated with the specimen index and path.
    pub fn render(
        &self,
        root_path: impl AsRef<Path>,
        print_jumper: bool,
        print_weights: bool,
    ) -> GenResult<()> {
        use std::thread;

        let root = root_path.as_ref();
        let chunk = self.species.len().div_ceil(EXPORT_CPU_COUNT).max(1);

        let chunk_errors: Vec<Option<(usize, PathBuf, GenError)>> = thread::scope(|scope| {
            let handles: Vec<_> = self
                .species
                .chunks(chunk)
                .enumerate()
                .map(|(c, specimens)| {
                    scope.spawn(move || {
                        let mut first_err: Option<(usize, PathBuf, GenError)> = None;
                        for (i, specimen) in (c * chunk..).zip(specimens) {
                            let file_name =
                                format!("Specimen_{i:03}_g{:0>4}.dot", self.generation_counter);
                            let file_path = root.join(file_name);
                            if let Err(err) = specimen.render(
                                &file_path,
                                &format!("Specimen_{i:03}"),
                                print_jumper,
                                print_weights,
                            ) && first_err.is_none()
                            {
                                first_err = Some((i, file_path, err));
                            }
                        }
                        first_err
                    })
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.join().expect("render worker thread panicked"))
                .collect()
        });

        if let Some((idx, path, err)) = chunk_errors.into_iter().flatten().next() {
            return Err(annotate_render_error(idx, &path, err));
        }
        Ok(())
    }


    /// Saves this population to `file_path` in the crate's versioned binary format (`FLPG\x01`).
    ///
    /// Tuning state and internal RNG state are not saved. Validates all population invariants
    /// before writing so every saved file is guaranteed to reload cleanly.
    pub fn save_to_file(&self, file_path: impl AsRef<Path>) -> GenResult<()> {
        crate::serialization::save_population(self, file_path.as_ref())
    }


    /// Loads a population from `file_path`, validating all structural and innovation-history
    /// invariants.
    ///
    /// Loaded populations start with a fresh entropy-seeded RNG; call [`set_seed`](Self::set_seed)
    /// before [`exploitation`](Self::exploitation) if you want deterministic continuation.
    ///
    /// Note: pre-1.0 (`v0.3.0` and earlier) files are rejected with [`ErrorKind::Serialization`].
    pub fn load_from_file(file_path: impl AsRef<Path>) -> GenResult<Self> {
        crate::serialization::load_population(file_path.as_ref())
    }
}

fn annotate_render_error(specimen_index: usize, path: &Path, err: GenError) -> GenError {
    let prefix = format!("specimen {specimen_index} ({})", path.display());
    match err.into_kind() {
        ErrorKind::Io(io_err) => {
            GenError::from(io::Error::new(io_err.kind(), format!("{prefix}: {io_err}")))
        }
        ErrorKind::Render(msg) => render_error(format!("{prefix}: {msg}")),
        ErrorKind::Serialization(msg) => serialization_error(format!("{prefix}: {msg}")),
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::cge::genes::{b, i, jr, n};
    use crate::cge::{Allele, Network, Node};
    use crate::genetic_algorithm::cmaes::TuningStop;
    use crate::genetic_algorithm::individual::{Awaiting, Phase};
    use std::collections::HashMap;

    fn pop(size: usize, inputs: usize, outputs: usize) -> Population<f32> {
        Population::new(size, inputs, outputs)
    }

    /// A 1-input, 1-output specimen around a fixture genome, every weight at 0.5.
    fn spec(genome: Vec<Node<f32>>, fitness: f32) -> Specimen<f32> {
        let mut s = Specimen::new(1, 1);
        s.ann = Network::from_genome(genome, 1, 1);
        for node in s.ann.genome.iter_mut() {
            node.w = 0.5;
        }
        s.fitness = fitness;
        s
    }

    /// `population` with its species swapped for fixtures, and its counters above them.
    fn with_species(mut population: Population<f32>, species: Vec<Specimen<f32>>) -> Population<f32> {
        population.species = species;
        population.reset_counters();
        population
    }

    // Fixtures share N0 = g1 and its I0 = g2; every other gene has its own gin.
    fn a() -> Vec<Node<f32>> {
        vec![n(0, 1, 1, 0), i(0, 2)]
    }
    fn with_bias() -> Vec<Node<f32>> {
        vec![n(0, 1, 2, 0), i(0, 2), b(3)]
    }
    fn with_jr() -> Vec<Node<f32>> {
        vec![n(0, 1, 2, 0), i(0, 2), jr(0, 4, 1)]
    }
    fn with_hidden(id: usize, gin: usize) -> Vec<Node<f32>> {
        vec![n(0, 1, 2, 0), i(0, 2), n(id, gin, 1, 1), i(0, gin + 1)]
    }

    fn weights(s: &Specimen<f32>) -> Vec<f32> {
        s.ann.genome.iter().map(|n| n.w).collect()
    }

    fn dirty(s: &mut Specimen<f32>) {
        s.update_input(&vec![1.0; s.ann.input_map.len()]);
        s.evaluate();
        assert!(s.ann.genome.iter().any(|n| n.is_neuron() && n.value != 0.0), "fixture not dirty");
    }

    fn all_clean(population: &Population<f32>) -> bool {
        population.species.iter().flat_map(|s| s.ann.genome.iter()).filter(|n| n.is_neuron()).all(|n| n.value == 0.0)
    }

    fn max_len(population: &Population<f32>) -> usize {
        population.species.iter().map(|s| s.ann.genome.len()).max().unwrap()
    }

    /// The seeds `evolve()` kept: the scored specimens at the front.
    fn seed_count(population: &Population<f32>) -> usize {
        population.species.iter().take_while(|s| !s.fitness.is_nan()).count()
    }

    fn score_all(population: &mut Population<f32>, fitness: f32) {
        for s in population.species.iter_mut() {
            s.fitness = fitness;
        }
    }

    #[test]
    fn seeds_respect_caps_and_rank() {
        let species = vec![
            spec(a(), 1.0),
            spec(a(), 0.9),
            spec(with_bias(), 0.8),
            spec(with_jr(), 0.7),
            spec(with_hidden(1, 5), 0.6),
            // A new neuron-id set: it would be picked if NaN were not excluded.
            spec(with_hidden(5, 9), f32::NAN),
        ];
        assert_eq!(Population::select_seeds(&species, 5), vec![0, 2, 4]);
    }

    #[test]
    fn ranking_breaks_exact_ties_by_length_and_handles_infinities() {
        let tie = vec![spec(with_hidden(1, 5), 1.0), spec(a(), 1.0)];
        assert_eq!(Population::select_seeds(&tie, 2), vec![1, 0]);

        let infinities = vec![
            spec(a(), f32::NEG_INFINITY),
            spec(with_hidden(1, 5), f32::INFINITY),
            spec(with_hidden(2, 7), 0.0),
        ];
        assert_eq!(Population::select_seeds(&infinities, 3), vec![1, 2, 0]);

        let mut population = pop(6, 1, 1);
        let fitnesses = [0.9, 0.1, f32::NAN, -0.5, f32::INFINITY, f32::NEG_INFINITY];
        for (s, &f) in population.species.iter_mut().zip(&fitnesses) {
            s.fitness = f;
        }
        population.sort_species_by_fitness();
        let sorted: Vec<f32> = population.species.iter().map(|s| s.fitness).collect();
        assert!(sorted[0].is_nan());
        assert_eq!(sorted[1..].to_vec(), vec![f32::NEG_INFINITY, -0.5, 0.1, 0.9, f32::INFINITY]);
    }

    #[test]
    fn evolve_returns_early_when_nothing_is_scored() {
        let species = vec![a(), with_bias(), with_hidden(1, 5), with_hidden(2, 7)];
        let mut population = with_species(pop(4, 1, 1), species.into_iter().map(|g| spec(g, f32::NAN)).collect());
        population.species.iter_mut().for_each(dirty);
        let keys: Vec<_> = population.species.iter().map(|s| s.ann.topology_key()).collect();

        population.evolve();

        assert_eq!(population.species.iter().map(|s| s.ann.topology_key()).collect::<Vec<_>>(), keys);
        assert_eq!(population.generation_counter, 0);
        assert!(all_clean(&population));
    }

    #[test]
    fn evolve_settles_a_lone_dirty_specimen() {
        let mut population = pop(2, 1, 1);
        population.species.truncate(1);
        let s = &mut population.species[0];
        s.ann.genome.iter_mut().for_each(|n| n.w = 0.5);
        s.fitness = 1.0;
        let (accepted, key) = (weights(s), s.ann.topology_key());
        // The as-is score becomes the best, and a candidate is handed out.
        s.exploit(DEFAULT_MAX_TUNING_STEPS);
        assert_ne!(weights(s), accepted);
        s.fitness = 0.5;
        dirty(s);

        population.evolve();

        assert_eq!(population.species.len(), 1);
        let s = &population.species[0];
        assert_eq!(s.ann.topology_key(), key);
        assert_eq!(weights(s), accepted);
        assert_eq!(s.fitness, 1.0);
        assert!(all_clean(&population));
        assert_eq!(population.generation_counter, 0);
    }

    #[test]
    fn recurrent_state_is_reset() {
        let self_loop = || {
            let mut s = Specimen::new(1, 1);
            s.ann = Network::from_genome(vec![n(0, 1, 2, 0), i(0, 2), jr(0, 3, 1)], 1, 1);
            s.ann.set_alpha(0.0);
            s.update_input(&[1.0]);
            s
        };
        // In place: 1 from a clean state, 2 from a dirty one.
        let score = |s: &mut Specimen<f32>| s.evaluate()[0];
        let mut population = with_species(pop(2, 1, 1), vec![self_loop(), self_loop()]);
        for s in population.species.iter_mut() {
            s.fitness = score(s);
        }

        population.evolve();

        let first = &mut population.species[0];
        assert!(first.ann.genome.iter().any(|n| n.allele == Allele::JumpRecurrent { source_id: 0 }));
        let accepted = first.fitness;
        assert_eq!(score(first), accepted);

        assert!(first.ann.genome[0].value != 0.0, "fixture not dirty");
        population.exploitation();
        assert!(all_clean(&population));
    }

    #[test]
    fn crossover_child_length_limit() {
        let p = spec(with_hidden(1, 3), 1.0);
        let q = spec(with_hidden(2, 5), 1.0);
        let p_bias = spec(vec![n(0, 1, 2, 0), i(0, 2), n(1, 3, 2, 1), i(0, 4), b(7)], 1.0);
        let q_bias = spec(vec![n(0, 1, 2, 0), i(0, 2), n(2, 5, 2, 1), i(0, 6), b(8)], 1.0);

        // At the limit: 4 + 1 + 1 input.
        assert_eq!(Population::crossover_child(&p, &q).map(|c| c.ann.genome.len()), Some(6));
        // Over it: the union has 8 genes, the limit is 5 + 2 = 7.
        assert!(Population::crossover_child(&p_bias, &q_bias).is_none());

        let mut population = with_species(pop(2, 1, 1), vec![p_bias.clone(), q_bias.clone(), p.clone(), q.clone()]);
        assert_eq!((population.gin, population.nn_id), (8, 3));
        population.set_crossover_rate(1.0);

        let fallback = population.make_child(&[p_bias.clone(), q_bias.clone()], 1.0);
        assert!(fallback.ann.is_valid());
        assert!(fallback.fitness.is_nan());
        assert!(fallback.ann.genome.len() <= 7);
        let key = fallback.ann.topology_key();
        assert!(key != p_bias.ann.topology_key() && key != q_bias.ann.topology_key());

        let union = population.make_child(&[p, q], 1.0);
        assert_eq!(union.ann.genome.len(), 6);
        let neurons: Vec<usize> = union.ann.topology_key().inputs.keys().copied().collect();
        assert_eq!(neurons, vec![0, 1, 2]);
    }

    /// Every gene as (gin, allele, id of the Neuron it belongs to).
    fn genes_with_parent(network: &Network<f32>) -> Vec<(usize, Allele, Option<usize>)> {
        let parsed = network.parse().expect("valid genome");
        let mut genes = Vec::new();
        for neuron in &parsed {
            let gene = &network.genome[neuron.index];
            genes.push((gene.gin, gene.allele, neuron.parent));
            for &(position, _) in &neuron.inputs {
                let gene = &network.genome[position];
                if !gene.is_neuron() {
                    genes.push((gene.gin, gene.allele, Some(neuron.id)));
                }
            }
        }
        genes
    }

    #[test]
    fn counters_never_reuse_a_gin() {
        let mut population = Population::new_from_example(8);
        assert_eq!((population.gin, population.nn_id), (13, 4));
        let mut ledger: HashMap<usize, (Allele, Option<usize>)> = HashMap::new();
        for s in &population.species {
            for (gin, allele, parent) in genes_with_parent(&s.ann) {
                ledger.insert(gin, (allele, parent));
            }
        }

        for _ in 0..20 {
            let (gin_before, nn_id_before) = (population.gin, population.nn_id);
            population.exploitation();
            score_all(&mut population, 0.0);
            population.evolve();

            assert!(population.gin >= gin_before && population.nn_id >= nn_id_before);
            for s in &population.species {
                assert!(s.ann.is_valid());
                for (gin, allele, parent) in genes_with_parent(&s.ann) {
                    match ledger.get(&gin) {
                        Some(known) => assert_eq!(known, &(allele, parent), "gin {} reused", gin),
                        None => {
                            assert!(gin > gin_before, "new gin {} not above {}", gin, gin_before);
                            ledger.insert(gin, (allele, parent));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn best_fitness_never_decreases() {
        let points = [(-0.9_f32, 0.3_f32), (-0.4, -0.8), (0.0, 0.5), (0.6, -0.2), (0.9, 0.9)];
        let score = |s: &Specimen<f32>| {
            let mut s = s.clone();
            let mse: f32 = points
                .iter()
                .map(|&(x, y)| {
                    s.update_input(&[x, y]);
                    (s.evaluate()[0] - (x * x + y * y) / 2.0).powi(2)
                })
                .sum::<f32>()
                / points.len() as f32;
            -mse
        };
        let mut population = pop(10, 2, 1);
        let mut best = f32::NEG_INFINITY;
        for _ in 0..50 {
            population.exploitation();
            for s in population.species.iter_mut() {
                s.fitness = score(s);
            }
            population.evolve();
            assert!(population.species[0].fitness >= best);
            best = population.species[0].fitness;
        }
    }

    #[test]
    fn growth_is_bounded() {
        let mut population = pop(20, 4, 2);
        for _ in 0..100 {
            population.exploitation();
            for s in population.species.iter_mut() {
                s.fitness = s.ann.genome.len() as f32;
            }
            let before = max_len(&population);
            population.evolve();
            assert!(max_len(&population) <= before + 5, "{} -> {}", before, max_len(&population));
        }
    }

    #[test]
    fn constant_fitness_never_grows_seeds() {
        let mut population = pop(20, 4, 2);
        // Too short for any convergence stop or trigger 1, so pruning stays out of this structure-search
        // check: under constant scores every prune is accepted, and merged seeds would let longer
        // children into their slots.
        population.set_max_tuning_steps(10);
        let mut previous: Option<Vec<usize>> = None;
        for _ in 0..300 {
            population.exploitation();
            score_all(&mut population, 0.0);
            population.evolve();
            let count = seed_count(&population);
            let mut lengths: Vec<usize> = population.species[..count].iter().map(|s| s.ann.genome.len()).collect();
            lengths.sort();
            if let Some(previous) = &previous {
                assert_eq!(count, 10);
                assert!(lengths.iter().zip(previous).all(|(now, before)| now <= before), "{:?} -> {:?}", previous, lengths);
            }
            if count == 10 {
                previous = Some(lengths);
            }
        }
        assert!(previous.is_some(), "the 10 seed slots never filled");
    }

    #[test]
    fn every_cycle_evolve_prunes_within_bound() {
        // One seed and one child per generation. Scored by genome length only, so the 3-gene leader
        // N0[I0, I1] keeps the lead, fires TolFun once fresh, and its 2-gene stop-time probe scores
        // inside the 0.1% band.
        let score = |s: &Specimen<f32>| match s.ann.genome.len() {
            3 => -3.0,
            2 => -3.0015,
            _ => -10.0,
        };
        let mut population = pop(2, 2, 1);
        let mut prev: Option<f32> = None;
        let mut accepted = false;
        for cycle in 0..2_000 {
            population.exploitation();
            let leader = &population.species[0];
            let probing = leader.awaiting == Some(Awaiting::PruneProbe)
                && matches!(&leader.phase, Phase::Tuning { tuner, .. } if tuner.stop == Some(TuningStop::TolFun));
            for s in population.species.iter_mut().filter(|s| !s.is_tuned()) {
                s.fitness = score(s);
            }
            // evolve()'s own settle records every pending score, the probe's included.
            population.evolve();
            let leader = &population.species[0];
            if probing {
                let report = format!("cycle {}: {:?} {:?}", cycle, leader.ann.genome, leader.best);
                assert_eq!((leader.ann.genome.len(), leader.fitness, leader.awaiting), (2, -3.0015, None), "{}", report);
                assert!(matches!(&leader.best, Some((w, f)) if w.len() == 2 && *f == -3.0015), "{}", report);
                assert!(matches!(&leader.phase, Phase::Tuning { tuner, .. } if tuner.n == 2), "{}", report);
                let (prev, now) = (f64::from(prev.expect("a generation before the probe")), f64::from(leader.fitness));
                assert!(now >= prev - 0.001 * prev.abs(), "{}: {} -> {}", report, prev, now);
                // Later leaders (3-gene children of the pruned seed) would prune again, by design.
                accepted = true;
                break;
            }
            if let Some(prev) = prev {
                assert!(leader.fitness >= prev, "cycle {}: the leader went from {} to {}", cycle, prev, leader.fitness);
            }
            prev = Some(leader.fitness);
        }
        assert!(accepted, "no stop-time probe was handed out and accepted within 2,000 cycles");
    }

    #[test]
    fn evolve_without_scoring_keeps_accepted_weights() {
        let mut population = pop(6, 2, 1);
        score_all(&mut population, 1.0);
        population.evolve();
        let seeds = seed_count(&population);
        let snapshot: Vec<_> = population.species[..seeds].iter().map(weights).collect();

        population.exploitation();
        for (s, accepted) in population.species[..seeds].iter().zip(&snapshot) {
            assert!(s.fitness.is_nan());
            assert!(&weights(s) != accepted, "no proposal was made");
        }
        population.evolve();

        for (s, accepted) in population.species[..seeds].iter().zip(&snapshot) {
            assert_eq!(&weights(s), accepted);
            assert_eq!(s.fitness, 1.0);
        }
    }

    #[test]
    fn wide_network_evolves() {
        // Structure operators only: networks this wide are never tuned.
        let mut population = pop(4, 784, 10);
        for _ in 0..3 {
            score_all(&mut population, 0.0);
            let before = max_len(&population);
            population.evolve();
            assert!(population.species.iter().all(|s| s.ann.is_valid()));
            assert!(max_len(&population) <= before + 785);
        }
    }

    #[test]
    fn shrunk_population_refills() {
        let species = vec![spec(a(), 1.0), spec(with_hidden(1, 5), 0.9), spec(with_hidden(2, 7), 0.8)];
        let keys: Vec<_> = species[..2].iter().map(|s| s.ann.topology_key()).collect();
        let mut population = with_species(pop(20, 1, 1), species);

        population.evolve();

        assert_eq!(population.species.len(), 3);
        assert_eq!(seed_count(&population), 2);
        assert_eq!(population.species[..2].iter().map(|s| s.ann.topology_key()).collect::<Vec<_>>(), keys);
        assert!(population.species[2].fitness.is_nan());
    }

    #[test]
    #[should_panic]
    fn crossover_rate_above_one_panics() {
        pop(2, 1, 1).set_crossover_rate(1.5);
    }

    #[test]
    #[should_panic]
    fn crossover_rate_nan_panics() {
        pop(2, 1, 1).set_crossover_rate(f32::NAN);
    }

    #[test]
    fn crossover_rate_one_does_not_stall() {
        // `with_bias` contains `a`, so every crossover of the two rebuilds `with_bias`.
        let seeds = vec![spec(a(), 1.0), spec(with_bias(), 1.0)];
        let keys: Vec<_> = seeds.iter().map(|s| s.ann.topology_key()).collect();
        let mut population = with_species(pop(4, 1, 1), seeds);
        population.species.push(spec(a(), f32::NAN));
        population.set_crossover_rate(1.0);

        population.evolve();

        assert_eq!(seed_count(&population), 2);
        let child = population.species[2].ann.topology_key();
        assert!(!keys.contains(&child), "the only child duplicates a seed");
    }

    #[test]
    fn weight_tuning_improves_best_fitness() {
        // Two-point target [(1.0 -> 2.0), (0.5 -> 1.5)]. No evolve(): the topology stays fixed, so
        // only weight tuning can improve the best accepted fitness.
        let points = [(1.0_f32, 2.0_f32), (0.5, 1.5)];
        let score = |s: &mut Specimen<f32>| {
            let mut copy = s.clone();
            let mse: f32 = points
                .iter()
                .map(|&(x, y)| {
                    copy.update_input(&[x]);
                    (copy.evaluate()[0] - y).powi(2)
                })
                .sum::<f32>()
                / points.len() as f32;
            -mse
        };
        let mut population = pop(10, 1, 1);
        let best = |population: &Population<f32>| {
            population.species.iter().map(|s| s.fitness).fold(f32::NEG_INFINITY, f32::max)
        };
        let keys: Vec<_> = population.species.iter().map(|s| s.ann.topology_key()).collect();

        // The first scores are the initial weights' (no proposal without an accepted state).
        population.exploitation();
        for s in population.species.iter_mut() {
            s.fitness = score(s);
        }
        let first_best = best(&population);
        for _ in 0..100 {
            population.exploitation();
            for s in population.species.iter_mut() {
                s.fitness = score(s);
            }
        }
        // Settle the last tries, so every fitness is an accepted one.
        population.species.iter_mut().for_each(|s| s.settle(DEFAULT_MAX_TUNING_STEPS));

        assert_eq!(population.species.iter().map(|s| s.ann.topology_key()).collect::<Vec<_>>(), keys);
        let final_best = best(&population);
        assert!(
            final_best > first_best,
            "expected weight tuning to improve the best fitness: first={} final={}",
            first_best,
            final_best
        );
    }

    #[test]
    fn cap_stops_after_exactly_three_steps() {
        let mut population = pop(4, 2, 1);
        population.set_max_tuning_steps(3);
        while !population.is_tuned() {
            population.exploitation();
            for s in population.species.iter_mut().filter(|s| !s.is_tuned()) {
                s.fitness = -weights(s).iter().map(|w| w * w).sum::<f32>();
            }
        }
        for s in &population.species {
            assert_eq!(s.phase, Phase::Tuned { stop: TuningStop::Cap, steps: 3 });
        }

        // A rule that fires on the cap's last step wins over the cap.
        let mut population = pop(4, 2, 1);
        population.set_max_tuning_steps(1);
        while !population.is_tuned() {
            population.exploitation();
            for s in population.species.iter_mut().filter(|s| !s.is_tuned()) {
                s.fitness = f32::NEG_INFINITY;
            }
        }
        for s in &population.species {
            assert_eq!(s.phase, Phase::Tuned { stop: TuningStop::EmptyStep, steps: 1 });
        }
    }

    /// −Σw², read from the genome.
    fn small_weights(s: &Specimen<f32>) -> f32 {
        -weights(s).iter().map(|w| w * w).sum::<f32>()
    }

    /// One documented cycle: exploitation(), then score every specimen still tuning.
    fn cycle(population: &mut Population<f32>, score: impl Fn(&Specimen<f32>) -> f32) {
        population.exploitation();
        for s in population.species.iter_mut().filter(|s| !s.is_tuned()) {
            s.fitness = score(s);
        }
    }

    fn tuner_of(s: &Specimen<f32>) -> &crate::genetic_algorithm::cmaes::Cmaes {
        match &s.phase {
            Phase::Tuning { tuner, .. } => tuner,
            phase => panic!("not tuning: {:?}", phase),
        }
    }

    #[test]
    fn evolve_mid_step_loses_no_score() {
        for &beats_best in &[false, true] {
            let mut population = pop(2, 2, 1);
            // Cycle 1 hands out the as-built weights, cycle 2 candidate 0, cycle 3 candidate 1.
            for _ in 0..2 {
                cycle(&mut population, small_weights);
            }
            population.exploitation();
            let k = 1;
            let mut pending = Vec::new();
            for (i, s) in population.species.iter_mut().enumerate() {
                assert_eq!(s.awaiting, Some(Awaiting::Candidate(k)));
                s.fitness = if beats_best { 1.0 + i as f32 } else { small_weights(s) };
                let told: Vec<Option<f64>> = tuner_of(s).values[..k].to_vec();
                pending.push((s.fitness, weights(s), s.best.clone().unwrap().1, told));
            }
            let seed = (0..2)
                .max_by(|&a, &b| {
                    let fitness = |i: usize| pending[i].0.max(pending[i].2);
                    fitness(a).partial_cmp(&fitness(b)).unwrap().then(b.cmp(&a))
                })
                .unwrap();
            let (score, candidate, best_before, told) = pending[seed].clone();

            population.evolve();
            population.evolve();

            let s = &population.species[0];
            let tuner = tuner_of(s);
            assert_eq!(tuner.values[k], Some(-f64::from(score)), "the pending score was recorded once, as scored");
            assert_eq!(&tuner.values[..k], &told[..], "the step's earlier values are kept");
            if beats_best {
                assert_eq!(weights(s), candidate);
                assert_eq!(s.fitness, score);
            } else {
                assert_eq!(s.fitness, best_before.max(score));
            }

            let (lambda, steps) = (tuner.lambda, tuner.steps);
            population.exploitation();
            assert_eq!(population.species[0].awaiting, Some(Awaiting::Candidate(k + 1)));
            for told in 1..=(lambda - k - 1) {
                let s = &mut population.species[0];
                s.fitness = small_weights(s);
                population.exploitation();
                let now = match &population.species[0].phase {
                    Phase::Tuning { tuner, .. } => tuner.steps,
                    Phase::Tuned { steps, .. } => *steps,
                    phase => panic!("{:?}", phase),
                };
                let expected = if told == lambda - k - 1 { steps + 1 } else { steps };
                assert_eq!(now, expected, "after {} of the step's remaining {} tells", told, lambda - k - 1);
            }
        }
    }

    #[test]
    fn finished_seeds_stay_tuned() {
        let mut population = pop(4, 2, 1);
        population.set_max_tuning_steps(50);
        while !population.is_tuned() {
            cycle(&mut population, small_weights);
        }
        population.evolve();
        let seeds = seed_count(&population);
        assert!(seeds >= 1);
        let snapshot: Vec<(Vec<f32>, f32)> = population.species[..seeds].iter().map(|s| (weights(s), s.fitness)).collect();
        assert!(population.species[..seeds].iter().all(Specimen::is_tuned));
        assert!(population.species[seeds..].iter().all(|s| s.phase == Phase::Fresh));
        for _ in 0..3 {
            cycle(&mut population, small_weights);
        }
        for (s, (w, f)) in population.species[..seeds].iter().zip(&snapshot) {
            assert!(s.is_tuned());
            assert_eq!(&weights(s), w);
            assert_eq!(s.fitness, *f);
        }
    }

    #[test]
    fn is_tuned_false_after_children() {
        let mut population = pop(4, 2, 1);
        population.set_max_tuning_steps(50);
        while !population.is_tuned() {
            cycle(&mut population, small_weights);
        }
        population.evolve();
        assert!(!population.is_tuned(), "the new children haven't been tuned");
        while !population.is_tuned() {
            cycle(&mut population, small_weights);
        }
        assert!(population.species.iter().all(Specimen::is_tuned));
    }

    #[test]
    fn budget_mode_evolve_keeps_best() {
        let mut population = pop(10, 2, 1);
        let score = |s: &Specimen<f32>| -weights(s).iter().map(|w| (w - 0.3).powi(2)).sum::<f32>();
        let mut best = f32::NEG_INFINITY;
        for c in 1..=60 {
            cycle(&mut population, score);
            if c % 5 == 0 {
                population.evolve();
                let now = population.species[0].fitness;
                assert!(now >= best, "cycle {}: best went from {} to {}", c, best, now);
                best = now;
            }
        }
    }

    #[test]
    fn all_nan_population_cannot_advance() {
        let mut population = pop(4, 2, 1);
        while !population.is_tuned() {
            cycle(&mut population, |_| f32::NAN);
        }
        let generation = population.generation_counter;
        population.evolve();
        assert_eq!(population.generation_counter, generation);
        assert!(population.species.iter().all(|s| s.fitness.is_nan()));
    }

    #[test]
    #[should_panic]
    fn max_tuning_steps_zero_panics() {
        pop(2, 1, 1).set_max_tuning_steps(0);
    }

    #[test]
    fn child_try_limit_only_doubles_when_crossover_can_run() {
        let mut p = pop(4, 1, 1);
        p.set_crossover_rate(0.0);
        assert_eq!(p.child_try_limit(1), CHILD_TRIES);
        assert_eq!(p.child_try_limit(2), CHILD_TRIES);

        p.set_crossover_rate(0.5);
        assert_eq!(p.child_try_limit(1), CHILD_TRIES);
        assert_eq!(p.child_try_limit(2), 2 * CHILD_TRIES);

        p.set_crossover_rate(1.0);
        assert_eq!(p.child_try_limit(3), 2 * CHILD_TRIES);
    }

    #[test]
    fn swapped_foreign_specimen_syncs_counters_after_settle_and_save_validates() {
        use crate::genetic_algorithm::individual::PendingPrune;
        use std::collections::HashSet;

        // Build a recipient population (counters gin = 2, nn_id = 1) with crossover off so every
        // child is produced by mutation.
        let mut pop = Population::with_seed(4, 1, 1, 77);
        pop.set_crossover_rate(0.0);

        // Inject a foreign evolved specimen with much higher GINs (up to 50) and hidden neuron
        // ids (up to 20), plus simulate a rejected pruning probe whose `original` restores hidden
        // neuron N20 (gin 50) only during settle() inside evolve()!
        let mut original_net = Network::from_genome(
            vec![n(0, 1, 2, 0), i(0, 2), n(20, 50, 1, 1), i(0, 51)],
            1,
            1,
        );
        original_net.genome[2].w = 0.0;
        let (pruned_net, removed) = original_net.pruned(2).expect("N20 is prunable");
        let mut foreign = Specimen::fresh(pruned_net);
        foreign.best = Some((vec![1.0, 1.0, 0.0, 1.0], 10.0));
        // Set up a pending prune probe that will be REJECTED (score -100 vs best 10) inside
        // settle(), restoring `original_net` (with N20, gin 50, 51).
        let tuner = crate::genetic_algorithm::cmaes::Cmaes::new(&[1.0, 1.0, 0.0, 1.0], &[0.1; 4]);
        let candidate = tuner
            .prune_candidate(&original_net.prunable())
            .expect("candidate");
        foreign.phase = Phase::Tuning {
            start: vec![1.0, 1.0, 0.0, 1.0],
            tuner: Box::new(tuner),
            pending: Some(Box::new(PendingPrune::new_for_test(
                original_net,
                removed,
                candidate,
            ))),
        };
        foreign.awaiting = Some(Awaiting::PruneProbe);
        foreign.fitness = -100.0;

        // Replace slot 0 with the foreign specimen, give it the winning best score (10.0) so it
        // becomes the primary seed.
        pop.species_mut()[0] = foreign;
        for s in pop.species_mut().iter_mut().skip(1) {
            s.fitness = -5.0;
        }

        // Evolve several times with crossover off to guarantee structural additions occur, and
        // verify BOTH per-specimen uniqueness AND full population-wide GIN/neuron-ID consistency.
        for _ in 0..8 {
            pop.evolve();
            crate::serialization::validate_population(&pop)
                .expect("population-wide GIN and neuron-ID invariants must hold after evolve");
            for s in pop.species() {
                let mut seen_gins = HashSet::new();
                for g in s.ann().genome() {
                    assert!(
                        seen_gins.insert(g.gin()),
                        "duplicate GIN {} after evolving swapped specimen",
                        g.gin()
                    );
                }
                assert!(s.ann().is_valid());
            }
            for s in pop.species_mut() {
                s.fitness = s.ann().genome().len() as f32;
            }
        }
        assert!(pop.gin > 51, "expected structural additions above injected GIN 51");
        assert!(pop.nn_id >= 21);

        // Now inject an incompatible specimen (wrong input_size = 3) and confirm save_to_file
        // fails loudly instead of writing an unloadable file.
        pop.species_mut()[1] = Specimen::new(3, 1);
        let path = std::env::temp_dir().join(format!(
            "fp_invalid_swap_save_{}.flpg",
            std::process::id()
        ));
        let err = pop.save_to_file(&path).unwrap_err();
        assert!(matches!(err.kind(), ErrorKind::Serialization(_)));
        assert!(!path.exists(), "invalid population must not write a file");
    }

    #[test]
    fn seeded_populations_replay_identically_for_mutation_and_crossover() {
        let score = |s: &mut Specimen<f32>| {
            let mut sum = 0.0_f32;
            for &(x, y) in &[(-0.5_f32, 0.25_f32), (0.0, 0.5), (0.75, -0.25)] {
                s.update_input(&[x, y]);
                let out = s.evaluate()[0];
                sum += (out - (x * x + y * y) * 0.5).powi(2);
            }
            -sum
        };

        for &crossover_rate in &[0.0_f32, 1.0_f32] {
            let run = |seed: u64| {
                let mut pop = Population::with_seed(6, 2, 1, seed);
                pop.set_crossover_rate(crossover_rate);
                pop.set_max_tuning_steps(3);
                for _ in 0..4 {
                    while !pop.is_tuned() {
                        pop.exploitation();
                        for s in pop.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
                            s.fitness = score(s);
                        }
                    }
                    pop.evolve();
                }
                pop
            };

            let p1 = run(12345);
            let p2 = run(12345);
            let p_diff = run(99999);
            assert_eq!(p1.generation(), p2.generation());
            assert_eq!(p1.species().len(), p2.species().len());
            for (s1, s2) in p1.species().iter().zip(p2.species().iter()) {
                assert_eq!(s1.ann(), s2.ann());
                assert_eq!(s1.fitness.to_bits(), s2.fitness.to_bits());
            }
            assert!(
                p1.species()
                    .iter()
                    .zip(p_diff.species().iter())
                    .any(|(a, b)| a.ann() != b.ann()),
                "different seeds must produce distinct trajectories"
            );
        }
    }
}
