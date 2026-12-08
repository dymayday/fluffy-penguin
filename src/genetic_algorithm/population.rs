//! A population of Specimens, evolved with EANT2's structure search.

use crate::cge::{Allele, TopologyKey};
use crate::error::*;
use crate::genetic_algorithm::individual::Specimen;
use rand::{seq::index, seq::SliceRandom, thread_rng, Rng};
use std::cmp::Ordering;
use std::collections::HashSet;


/// The number of concurrent process used during the visualisation export phase to SVG.
const EXPORT_CPU_COUNT: usize = 4;
/// Default probability that a child is the crossover of two seeds rather than a mutated seed.
const DEFAULT_CROSSOVER_RATE: f32 = 0.5;
/// Attempts at a child with a new structure, then as many mutation-only attempts, before the
/// last one is kept anyway.
const CHILD_TRIES: usize = 10;
/// Default cap on a specimen's CMA-ES steps (the 2008 EANT2 chapter's "few fevals" setting).
pub(crate) const DEFAULT_MAX_TUNING_STEPS: usize = 10_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Population<T> {
    pub species: Vec<Specimen<T>>,
    pub generation_counter: usize,
    /// The largest Global Innovation Number in use.
    gin: usize,
    /// The unique ID of the next new Neuron added to the linear genome by structural mutation.
    nn_id: usize,
    /// The maximum number of seeds `evolve()` keeps.
    lambda: usize,
    /// Probability that a child comes from crossover.
    crossover_rate: f32,
    /// Cap on each specimen's CMA-ES steps.
    max_tuning_steps: usize,
}


impl Population<f32> {
    /// A population of minimal networks: one Neuron per output, connected to every input.
    pub fn new(population_size: usize, input_size: usize, output_size: usize) -> Self {
        assert!(population_size >= 2, "population size should be >= 2.");
        assert!(input_size >= 1, "input size should be >= 1.");
        assert!(output_size >= 1, "output size should be >= 1.");
        Population::from_species(
            (0..population_size)
                .map(|_| Specimen::new(input_size, output_size))
                .collect(),
        )
    }


    /// New population of only specimen from the example.
    pub fn new_from_example(population_size: usize) -> Self {
        assert!(population_size >= 2, "population size should be >= 2.");
        Population::from_species((0..population_size).map(|_| Specimen::new_from_example()).collect())
    }


    fn from_species(species: Vec<Specimen<f32>>) -> Self {
        let lambda = species.len() / 2;
        let mut population = Population {
            species,
            generation_counter: 0,
            gin: 0,
            nn_id: 0,
            lambda,
            crossover_rate: DEFAULT_CROSSOVER_RATE,
            max_tuning_steps: DEFAULT_MAX_TUNING_STEPS,
        };
        population.reset_counters();
        population
    }


    /// Sets the counters from the genomes: the largest gin, and the largest Neuron id + 1.
    fn reset_counters(&mut self) {
        let genes = || self.species.iter().flat_map(|s| s.ann.genome.iter());
        let gin = genes().map(|n| n.gin).max().unwrap_or(0);
        let nn_id = genes()
            .filter_map(|n| match n.allele {
                Allele::Neuron { id } => Some(id + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        self.gin = gin;
        self.nn_id = nn_id;
    }


    /// Sets the maximum number of seeds `evolve()` keeps. It defaults to half the population.
    pub fn with_lambda(mut self, lambda: usize) -> Self {
        self.set_lambda(lambda);
        self
    }


    /// Shrinks the population size to fit a desired value.
    /// Warning: shrinking the population after an evolution process has occured will result in a
    /// duplication of some specimen if the new population size is smaller than the previous one.
    pub fn shrink_to(mut self, population_size: usize) -> Self {
        // If there is enought blood to feed our needs, we just cut through some species from the population.
        if population_size <= self.species.len() {
            self.species.truncate(population_size);
        } else {
            // But if there is not enough individual to satisfy our appetite, we fill the extra slots
            // with unscored copies of the networks we have in stock (without their tuning state).
            let extra: Vec<Specimen<f32>> = self
                .species
                .iter()
                .cycle()
                .take(population_size - self.species.len())
                .map(Specimen::offspring_of)
                .collect();
            self.species.extend(extra);
        }
        self
    }


    /// Sets the maximum number of seeds `evolve()` keeps. It defaults to half the population.
    pub fn set_lambda(&mut self, lambda: usize) -> &mut Self {
        assert!(lambda >= 1, "lambda should be >= 1.");
        self.lambda = lambda;
        self
    }


    /// Sets the probability that a child is the crossover of two seeds; 0 turns crossover off.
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
        for specimen in &mut self.species {
            specimen.exploit(cap);
        }
    }


    /// Whether every specimen's weight tuning has ended: the moment to call `evolve()`.
    pub fn is_tuned(&self) -> bool {
        self.species.iter().all(Specimen::is_tuned)
    }


    /// Sets the cap on each specimen's CMA-ES steps (default 10,000). Lowering it takes effect at
    /// the next `exploitation()`; raising it doesn't restart finished tuning.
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

        // Seeds are moved out, not cloned: their tuning state can be megabytes.
        let picked = Population::select_seeds(&self.species, self.lambda.min(size - 1));
        let mut pool: Vec<Option<Specimen<f32>>> = std::mem::take(&mut self.species).into_iter().map(Some).collect();
        let seeds: Vec<Specimen<f32>> = picked.into_iter().map(|k| pool[k].take().expect("a seed is picked once")).collect();
        let mut structures: HashSet<TopologyKey> = seeds.iter().map(|s| s.ann.topology_key()).collect();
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
                let crossover_rate = if attempt < CHILD_TRIES { self.crossover_rate } else { 0.0 };
                child = self.make_child(&seeds, crossover_rate);
                key = child.ann.topology_key();
            }
            structures.insert(key);
            children.push(child);
        }

        self.species = seeds.into_iter().chain(children).collect();
        self.generation_counter += 1;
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


    /// The crossover of `a` and `b`, unless it is invalid or grew more than one structural
    /// change could have (one sub-network: 1 + input count genes) beyond its longer parent.
    fn crossover_child(a: &Specimen<f32>, b: &Specimen<f32>) -> Option<Specimen<f32>> {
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
    fn make_child(&mut self, seeds: &[Specimen<f32>], crossover_rate: f32) -> Specimen<f32> {
        let mut rng = thread_rng();
        if seeds.len() >= 2 && rng.gen_bool(f64::from(crossover_rate)) {
            let pair = index::sample(&mut rng, seeds.len(), 2);
            if let Some(child) = Population::crossover_child(&seeds[pair.index(0)], &seeds[pair.index(1)]) {
                return child;
            }
        }
        let mut child = seeds.choose(&mut rng).expect("evolve keeps at least one seed").offspring_of();
        // The counters move even if `evolve` redraws this child, so no gin or id is reused.
        let (gin, nn_id) = child.structural_mutation(self.gin, self.nn_id);
        self.gin = gin;
        self.nn_id = nn_id;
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


    /// Visualisation of the artificial neural network of each specimen of our population with
    /// GraphViz.
    pub fn render(&self, root_path: &str, print_jumper: bool, print_weights: bool) {
        use futures::future::{lazy, Future};
        use tokio_threadpool::Builder;
        // use std::time::Duration;
        use std::path::Path;

        let pool = Builder::new()
            .pool_size(EXPORT_CPU_COUNT)
            // .keep_alive(Some(Duration::from_secs(30))) // Time out handler. We don't currently need it.
            .build();

        // Specimen rendering are done in parallele using a thread pool.
        for (i, specimen) in self.species.iter().map(Specimen::offspring_of).enumerate() {
            let file_name: String =
                format!("Specimen_{:03}_g{:0>4}.dot", i, self.generation_counter);
            let file_path = Path::new(root_path).join(&file_name);
            let file_path: String = file_path.to_string_lossy().to_string();

            pool.spawn(lazy(move || {
                match specimen.render(
                    &file_path,
                    &format!("Specimen_{:03}", i),
                    print_jumper,
                    print_weights,
                ) {
                    Some(_) => Ok(()),
                    None => panic!("Fail to render Specimen {}.", i),
                }
            }));
        }

        pool.shutdown()
            .wait()
            .expect("Fail to shutdown the thread pool.");
    }


    /// Save a Population to a file using 'Bincode' serialization
    /// https://github.com/TyOverby/bincode
    pub fn save_to_file(&self, file_name: &str) -> GenResult<()> {
        use crate::utils::create_parent_directory;
        use bincode::serialize_into;
        use std::fs::File;
        use std::io::BufWriter;


        create_parent_directory(file_name)?;

        let stream = BufWriter::new(File::create(file_name)?);
        serialize_into(stream, &self)?;

        Ok(())
    }


    /// Load a Specimen from a Bincode file.
    /// https://github.com/TyOverby/bincode
    pub fn load_from_file(file_name: &str) -> GenResult<Self> {
        use bincode::deserialize_from;
        use std::fs::File;
        use std::io::BufReader;

        let stream = BufReader::new(File::open(file_name)?);

        Ok(deserialize_from(stream)?)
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
            genes.push((gene.gin, gene.allele.clone(), neuron.parent));
            for &(position, _) in &neuron.inputs {
                let gene = &network.genome[position];
                if !gene.is_neuron() {
                    genes.push((gene.gin, gene.allele.clone(), Some(neuron.id)));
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
}
