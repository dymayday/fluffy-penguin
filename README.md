# fluffy-penguin

Implementation of the EANT2 genetic algorithm in Rust, because both are awesome =]

[Here](https://towardsdatascience.com/neat-an-awesome-approach-to-neuroevolution-3eca5cc7930f) you can find a good article about the algorithm that inspired EANT2.

[![Rust](https://github.com/dymayday/fluffy-penguin/actions/workflows/rust.yml/badge.svg)](https://github.com/dymayday/fluffy-penguin/actions/workflows/rust.yml)

- [fluffy-penguin](#fluffy-penguin)
  - [About](#about)
  - [Requirements](#requirements)
  - [Usage](#usage)
  - [Visualisation](#visualisation)
  - [Examples](#examples)
  - [TODO](#todo)

## About

This library use Evolutionary algorithms ([EA](https://en.wikipedia.org/wiki/Evolutionary_algorithm)) to automatically evolve the topology of the artificial neural networks of each individual in a population.

> Evolutionary Algorithms belong to the Evolutionary Computation field of study concerned with computational methods inspired by the process and mechanisms of biological evolution. The process of evolution by means of natural selection (descent with modification) was proposed by Darwin to account for the variety of life and its suitability (adaptive fit) for its environment. The mechanisms of evolution describe how evolution actually takes place through the modification and propagation of genetic material (proteins). Evolutionary Algorithms are concerned with investigating computational systems that resemble simplified versions of the processes and mechanisms of evolution toward achieving the effects of these processes and mechanisms, namely the development of adaptive systems. Additional subject areas that fall within the realm of Evolutionary Computation are algorithms that seek to exploit the properties from the related fields of Population Genetics, Population Ecology, Coevolutionary Biology, and Developmental Biology.
> -- <cite>[cleveralgorithms.com](http://www.cleveralgorithms.com/nature-inspired/evolution.html)</cite>

Artificial neural networks are characterized by their _structure_ (_topology_) and their parameters (which includes the weights of connections). When an ANN is to be developed for a given problem, two aspects need therefore to be considered:

- What should be the structure (or, topology) of the network?
- Given the structure of the neural network, what are the optimal values for its _parameters_?

*EANT2*, _Evolutionary Acquisition of Neural Topologies_, is an evolutionary reinforcement learning  system that is suitable for learning and adapting to the environment through interaction. It combines the principles of neural networks, reinforcement learning and evolutionary methods.

## Requirements

- Rust compiler: See https://www.rust-lang.org or https://doc.rust-lang.org/book/second-edition/ch01-01-installation.html
- [Graphviz](http://www.graphviz.org/): used to export to SVG the rendered artificial neural networks.

## Usage

Because this crate is still a work in progress, it's not yet published on [crates.io](https://crates.io/) so you need to add this to your `Cargo.toml`:

```toml
[dependencies]
fluffy-penguin = { git = "https://github.com/dymayday/fluffy-penguin.git" }
```

Initializing the algorithm is simple:
```rust
use fluffy_penguin::genetic_algorithm::Population;

let population_size: usize = 16;
let input_size: usize = 8;
let output_size: usize = 9;

// `Population::new` seeds from OS entropy; `with_seed` makes the run reproducible.
let mut population: Population<f32> =
    Population::with_seed(population_size, input_size, output_size, 42);

loop {
    // Gives each specimen still tuning its next weights to try (CMA-ES), and sets its fitness to NaN.
    population.exploitation();

    // The score/fitness function is yours to implement: score every specimen still tuning, in
    // place. A high value needs to represent a better fitness.
    for specimen in population.species_mut().iter_mut().filter(|s| !s.is_tuned()) {
        specimen.fitness = compute_specimen_fitness(specimen);
    }

    // EANT2's structure step, once every structure's weights have been tuned until a stopping rule
    // fired: keep the best structures, add children one change away from them.
    if population.is_tuned() {
        population.evolve();
    }
}
```

A few rules keep the search honest:
- Score each specimen in place (or on a copy of `specimen.ann()`), never on a clone of the whole specimen: a clone copies its tuning state.
- Scores must stay comparable from one cycle to the next: don't change the task data or a network setting such as `alpha` mid-run.
- Save right after `evolve()`. Mid-tuning, a specimen's genome holds the candidate being tried or a pruned trial network, not its best weights. Tuning state is never saved: a loaded specimen restarts tuning from its saved weights, taking its saved `fitness` as their score.
- So reset a loaded specimen's `fitness` to `f32::NAN` before its first `exploitation()` when that saved score isn't one your current scoring function would give.
- Saves use a versioned binary format (`FLPG\x01`) that is incompatible with files written by `v0.3.0` and earlier: loading one returns an error.
- If your scoring function only returns NaN, every specimen finishes tuning unscored and `evolve()` can't advance (`population.generation()` stays put).
- `Population::with_seed` (or `set_seed`) makes runs reproducible, bit for bit, for the same crate version, resolved `rand`/`rand_distr` versions, target architecture, and a deterministic scoring sequence. A loaded population starts with a fresh RNG unless you re-seed it with `set_seed`.
- Each specimen's tuning stops by itself (`specimen.tuning_stop()` says why), or after `set_max_tuning_steps()` CMA-ES steps (10,000 by default). Calling `evolve()` earlier, every k cycles, also works: seeds carry their unfinished tuning into the next generation. With pruning, a seed still tuning can then accept a prune, so the population's best can drop by up to 0.1% per accepted prune.
- Weight tuning also prunes (EANT2, 2009): when tuning converges, the least significant connection is tried at weight 0 and removed if the score drops by at most 0.1%.
- CMA-ES keeps an n×n covariance matrix per specimen (about 2·n² `f64`s, 1.4 MB at n = 300) and decomposes it in O(n³) every few steps, so keep networks to a few hundred weights.

The *score/fitness* function is the representation of 'how well an _individual_ performs' in a population for the defined problem. A high value means a high fit.

## Visualisation

You can visualize the structure and the parameters of the ANNs by calling the `render()` method on a Population/Individual instance:

```rust
let population_size: usize = 8;
let input_size: usize = 8;
let output_size: usize = 9;

let population: Population<f32> = Population::new(population_size, input_size, output_size);

let viz_dir = "tmp/basic/";
let print_jumper = false; // Keep it false for a better visual experience
let print_weights = false; // Can increase the rendering time to SVG by a lot
// Needs Graphviz's `dot` on the PATH; returns an error if any specimen fails to render.
population.render(viz_dir, print_jumper, print_weights)?;
```

And this should give you the representation of each individual in the population close to something like this before any mutation/neuro-evolution:

![The representation of an individual artificial neural network before any mutation or neuro-evolution](doc/Specimen_example_at_initial_generation.svg)

And something marvellous like this after quite a few generations:

![The representation of an individual artificial neural network after a few generations](doc/Specimen_example.svg)

## Examples

You can run a simple math equation fitting by running:

```bash
cargo run --example basic --release
```

The MNIST example is still a work in progress at the moment and need some serious work on the score/fitness algorithm, but you can still run it with (it shrinks the images to 7×7, so the networks stay small enough for CMA-ES):

```bash
cargo run --example mnist --release
```

## TODO

- [X] Implement CMA-ES (Covariance Matrix Adaptation - Evolution Strategy) for weight tuning.
- [ ] Implement its multi-objective optimization (MO-CMA-ES).
- [ ] Add advanced scoring methods (looking into python's scikit-learn library might be a good start).
- [X] Implement the EANT2 pruning method of unnecessary connections during neuro-evolution.
- [X] Improve API documentation.
- [X] Limit the number of concurrent renderer process and put it in a non blocking thread.
- [X] Fix dependencies versions when hitting first beta.
