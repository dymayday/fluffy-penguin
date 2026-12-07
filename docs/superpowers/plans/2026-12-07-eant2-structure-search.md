# EANT2 Structure Search (project 1 of 3) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the per-neuron-`pm` mutate-everything loop with EANT2's structure search, so genomes stop growing exponentially:
- `exploitation()` becomes a (1+1) weight tuner;
- `evolve()` picks ranked seeds under the diversity caps and refills the population with children, each one change away from a seed.

**Architecture:**
- A new file, `src/cge/structure.rs`, holds everything that reads or edits genome *structure*: the parser, `is_valid`, the topology key and the five operators. It is a second `impl Network<f32>` block, and its helpers are crate-private.
- `Specimen` gains an accepted-state field and a settle rule.
- `Population` is rewritten around `select_seeds` and child creation.
- Crossover keeps its gin-aligned union, and gains a source-key dedup and a growth cap.

**Tech Stack:** Rust 2018, `rand` 0.6, `serde`/`bincode` 1, `fnv`; no new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-07-eant2-structure-search-design.md` (approved). Read it before every task: tasks point to its exact rules by section name.

## Global Constraints

- **Dependencies:** none added; `Cargo.toml` is unchanged.
- **`rand` 0.6 API:** `gen_range(lo, hi)`, `gen_bool(p: f64)`, `SliceRandom::{shuffle, choose}`, `rand::seq::index::sample`.
- **bincode compatibility:**
  - `Allele::Bias` is appended **after** `NaN`, so variant indices don't change.
  - `Specimen`, `Network` and `Node` files written by master must load: Task 1's fixture test stays green after every task.
- **Quiet, pure checks:** `is_valid` and the operators never print, and `is_valid` never changes the network.
- **Counter convention, everywhere:**
  - `gin` is the largest gin already used, so a new gene takes `gin + 1`.
  - `nn_id` is the next free neuron id.
- **Sizes:** input count is `ann.input_map.len()` and output count is `ann.output_size`, never `Specimen.input_size`/`output_size`.
- **Pinned values:**
  - new-gene `sigma` 0.1, with the `LEARNING_RATE_THRESHOLD` floor (1e-4) unchanged;
  - `crossover_rate` defaults to 0.5, and `lambda` to `population_size / 2`;
  - at most 10 tries per child;
  - add-sub-network connects each input with p = 0.5, and at least 1;
  - single-op growth is `1 + input count`.
- **New public API:** the spec's list only: `set_crossover_rate`, the one-operator `structural_mutation(gin, nn_id)`, and the changed constructors.
  - New helpers stay `pub(crate)`: `Source`, `Allele::source`, `reset_state`, `parse`, `TopologyKey`, `topology_key` and the five operators.
  - `is_valid` stays `pub`.
- **Delete what the new loop replaces:**
  - the spec's "API changes" list;
  - `gen_random_jumper_connection` and its helper. `add_connection` replaces them, and they create the duplicate edges the new `is_valid` rejects.

  Nothing else is deleted. In particular, `basic.rs`'s `_basic` and `_n_argmin` stay.
- **Green after every task:** `cargo test` must pass at the end of each task. It builds the examples too, so every task ports the callers it breaks.
- **Commits:** commit steps run only once the owner has OK'd commits on `feat/eant2-structure-search`.
- **Failed gate in Task 9:** stop and report the numbers. Don't tune defaults.
- **No scripted RNG:** a seedable RNG is a spec non-goal, so tests don't script random draws.
  - The growth bound holds on every draw.
  - The constant-fitness test's slot-fill assertion holds with overwhelming probability. Each generation's add-sub-network children open new similar-groups, so the 10 slots fill in about 5 generations out of 300.

## Review Focus

Five inputs the spec implies but no spec test pins. Each one gets a test in Task 7; the settle half of item 3 is tested in Task 5.
1. **The user calls `exploitation()` then `evolve()` without scoring in between.** Expected: the unscored proposals are discarded, and every seed comes out of `evolve()` with its accepted weights and fitness.
2. **A wide network (784 inputs, 10 outputs, the MNIST example's shape).** Expected: `evolve()` doesn't panic, every specimen stays valid, and the longest genome grows by at most 785 genes per call.
3. **Infinite fitness values (`+inf`, `-inf`).** Expected: ranking and settle treat them as ordinary numbers; `+inf` ranks first, and nothing panics.
4. **`species` shrunk by the user below `lambda + 1`.** Expected: exactly N − 1 seeds when N − 1 distinct eligible structures exist, and the population refills to exactly N.
5. **A `new_from_example` population (the paper's genome, with JF and JR) evolving with crossover on.** Expected: every specimen stays valid, and no gin is ever reused.

---

### Task 1: Master fixture (old-file test)

**Files:**
- Create: `tests/fixtures/specimen_master.bc`
- Create: `tests/old_files.rs`

**Interfaces:**
- Consumes: master's `Specimen::new_from_example`, `save_to_file`, `load_from_file`, `update_input` and `evaluate`.
- Produces: a regression test that stays green after every later task.

- [ ] **Step 1: Generate the fixture on unmodified master code.**
  - Add a temporary `#[test] #[ignore] fn write_fixture()` to `tests/old_files.rs`.
  - It saves `Specimen::new_from_example()` to `tests/fixtures/specimen_master.bc`.
  - It then prints the outputs of two `evaluate()` calls on that specimen with input `[0.5, -0.25]`. The second call exercises the JR state.
  - Run `cargo test --test old_files -- --ignored --nocapture write_fixture`, and note both printed vectors.
- [ ] **Step 2: Replace the generator with the real test.** Delete `write_fixture`, and write:

```rust
#[test]
fn master_specimen_file_loads_and_evaluates() {
    let mut s = Specimen::load_from_file("tests/fixtures/specimen_master.bc");
    s.update_input(&[0.5, -0.25]);
    assert_eq!(s.evaluate(), vec![/* first printed output, exact */]);
    assert_eq!(s.evaluate(), vec![/* second printed output, exact */]);
}
```

- [ ] **Step 3: Run it.** `cargo test --test old_files`. Expected: PASS.
- [ ] **Step 4: Commit.** `git add tests/old_files.rs tests/fixtures/specimen_master.bc && git commit -m "test: pin loading of master-format Specimen files"`

---

### Task 2: Bias gene, source keys, new-gene sigma, state reset, `neuron_map`

**Files:**
- Modify: `src/cge/node.rs` (enum, `Node::new`, `Display`)
- Modify: `src/cge/network.rs`:
  - `evaluate` (line 520);
  - `update_network_attributes` (lines 486–504);
  - `render_to_dot`, `pretty_print` and `_pretty_print_refs`.
- Modify: `src/cge/mod.rs` (`pub(crate) use self::node::Source;`)
- Test: `src/lib.rs` (`mod network` tests)

**Interfaces:**
- Produces:
  - `Allele::Bias`, the last variant.
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)] pub(crate) enum Source { Input(usize), Forward(usize), Recurrent(usize), Bias, Neuron(usize) }`, in `node.rs`.
  - `impl Allele { pub(crate) fn source(&self) -> Option<Source> }`. It maps:
    - `Input{label}` → `Input(label)`;
    - `JumpForward` → `Forward`, and `JumpRecurrent` → `Recurrent`;
    - `Bias` → `Bias`, and `Neuron{id}` → `Neuron(id)`;
    - `NaN` → `None`.
  - `pub const NEW_GENE_SIGMA: f32 = 0.1;` in `node.rs`. `Node::new` uses it for `sigma`, which removes `node.rs`'s import of `LEARNING_RATE_THRESHOLD`.
  - `impl Network<f32> { pub(crate) fn reset_state(&mut self) }` sets `value = 0.0` on every `Neuron` gene.

- [ ] **Step 1: Write the failing tests** in `src/lib.rs`, `mod network`:

```rust
#[test]
fn bias_evaluates_to_its_weight() {
    // N0[ I0, B ], α = 0, input 2: 2*0.5 + 0.25
    let genome = vec![
        Node::new(Neuron { id: 0 }, 1, 1.0, -1, 0),
        Node::new(Input { label: 0 }, 2, 0.5, 1, 999),
        Node::new(Bias, 3, 0.25, 1, 999),
    ];
    let mut net = Network { genome, input_map: vec![2.0], neuron_map: vec![], neuron_indices_map: FnvHashMap::default(), output_size: 1, alpha: 0.0 };
    assert_eq!(net.evaluate(), Some(vec![1.25]));
    assert_eq!(format!("{}", net.genome[2]).trim(), "B");
}

#[test]
fn neuron_map_does_not_grow_with_neuron_ids() {
    let genome = vec![
        Node::new(Neuron { id: 1_000_000 }, 1, 1.0, 0, 0),
        Node::new(Input { label: 0 }, 2, 1.0, 1, 999),
    ];
    let mut net = Network { genome, input_map: vec![1.0], neuron_map: vec![], neuron_indices_map: FnvHashMap::default(), output_size: 1, alpha: 1.0 };
    net.update();
    assert!(net.neuron_map.len() <= 1);
}

#[test]
fn reset_state_zeroes_neuron_values() {
    let mut net = Network::build_from_example();
    net.evaluate();
    assert!(net.genome.iter().any(|n| n.is_neuron() && n.value != 0.0));
    net.reset_state();
    assert!(net.genome.iter().filter(|n| n.is_neuron()).all(|n| n.value == 0.0));
}

#[test]
fn new_genes_get_a_usable_step_size() {
    assert_eq!(Node::new(Input { label: 0 }, 1, 0.0, 1, 999).sigma, 0.1);
}
```

- [ ] **Step 2: Run them.** `cargo test --lib network::` Expected: compile FAIL (`Bias` unknown).
- [ ] **Step 3: Implement.**
  - The `Bias` arm in `evaluate` pushes `node.w`.
  - `Display` writes `B`, padded like the others.
  - `render_to_dot` treats `Bias` like an input labelled `B`.
  - `pretty_print` and `_pretty_print_refs` print ` B`.
  - `update_network_attributes` keeps only the `neuron_indices_map` line, which drops the `neuron_map` resize and the `.unwrap()` that panics on an empty genome.
- [ ] **Step 4: Run.** `cargo test` Expected: all PASS, Task 1 included.
- [ ] **Step 5: Commit.** `git commit -am "feat(cge): add Bias gene, source keys, reset_state; stop neuron_map growth"`

---

### Task 3: Parser, side-effect-free `is_valid`, topology key

**Files:**
- Create: `src/cge/structure.rs` (`impl Network<f32>` + `#[cfg(test)] mod tests`)
- Modify: `src/cge/mod.rs` (`mod structure; pub(crate) use self::structure::TopologyKey;`)
- Modify: `src/cge/network.rs` (delete the old `is_valid`, lines 641–680)
- Modify: `src/lib.rs` (a temporary one-line change to the `specimen::structural_mutation` test, explained in Step 5)

**Interfaces:**
- Consumes: `Source`, `Allele::source()` (Task 2).
- Produces:
  - `pub(crate) struct ParsedNeuron { pub id: usize, pub index: usize, pub end: usize, pub depth: u16, pub parent: Option<usize>, pub inputs: Vec<(usize, Source)> }`.
    - `index` is the neuron gene's position, and `end` is one past its sub-genome.
    - `parent` is the parent's neuron **id**.
    - `inputs` holds the direct inputs as (genome position, source), in genome order, with child neurons as `Source::Neuron(id)`.
  - `pub(crate) fn parse(&self) -> Option<Vec<ParsedNeuron>>` returns the neurons in **genome order**. Code that has a neuron id must look it up by id, never index this vector with it.
    - `parse` owns these checks: `output_size ≥ 1`, input count ≥ 1, the genome parses into exactly `output_size` trees with nothing left over, arity, leaf iota, input labels, no `NaN`, depths, and unique ids.
    - `None` means one of them failed.
  - `pub fn is_valid(&self) -> bool` (now `&self`). It returns `parse().is_some()`, plus its own checks: jumper sources exist, a JF source is deeper than its target, no duplicate edges, and an evaluation of a clone with all inputs at 1.0 returns `output_size` outputs.
  - `#[derive(Clone, Debug, PartialEq, Eq, Hash)] pub(crate) struct TopologyKey { pub roots: Vec<usize>, pub inputs: BTreeMap<usize, Vec<Source>> }`, where each `Vec<Source>` is sorted.
  - `pub(crate) fn topology_key(&self) -> TopologyKey`. It `expect`s a parseable genome.
  - `impl TopologyKey { pub(crate) fn is_similar(&self, other: &Self) -> bool }`: same set of neuron ids (`inputs.keys()`).
  - `#[cfg(test)] pub(crate) fn from_genome(genome: Vec<Node<f32>>, input_count: usize, output_size: usize) -> Network<f32>`: inputs at 0.0, `alpha` 1.0, and `update()` called. Every later test builds its fixtures with it.

- [ ] **Step 1: Write the failing tests** in `structure.rs`. `N`, `I`, `JF`, `JR` and `B` stand for `Node::new` calls with the iota and depth each fixture implies.
  - `topology_key_ignores_gin_weight_and_order`:
    - `N0[I0, I1]` and `N0[I1, I0]`, built with different gins and weights, have equal keys.
    - The two-output `N0[I0], N1[I0]` and `N1[I0], N0[I0]` have keys that differ only in `roots`.
  - `is_valid_rejects_without_hanging`: each fixture returns `false`, and leaves `input_map` and every gene `value` unchanged:
    - a cyclic JF: `N0[JF(0)]`, JF depth 1;
    - a bad iota: two outputs, `N0[N2[I0]], N1[JF(2)]` (1 input). First assert this genome is **valid** with the JF's iota at 1; then set that iota to 2;
    - a top-level input: `N0[I0], I0`;
    - an out-of-range label: `N0[I1]` with 1 input.
  - `is_valid_accepts_and_leaves_state`: take `Network::build_from_example()` with `input_map = [0.3, -0.7]`, after one `evaluate()` so its neuron values are non-zero. `is_valid()` returns `true`, and `input_map` and every `value` are unchanged.
  - `is_valid_rejects_duplicate_edges_and_bad_jumpers`:
    - each returns `false`:
      - `N0[I0, I0]`;
      - `N0[I0, JR(7)]` (missing source);
      - `N0[I0, N1[I0, JF(0)]]` (JF source not deeper).
    - `N0[N1[I0], JF(1), JR(1)]` is accepted: `Neuron(1)`, `Forward(1)` and `Recurrent(1)` are three different keys.
- [ ] **Step 2: Run.** `cargo test --lib structure::` Expected: compile FAIL.
- [ ] **Step 3: Implement `parse`.** It makes one left-to-right pass with a stack of (index into `out`, inputs still expected):

```rust
// before the loop: output_size == 0 || input_map.is_empty() → None
for (i, node) in genome.iter().enumerate() {
    let parent = stack.last().map(|&(p, _)| p);          // index into `out`
    if let Some(top) = stack.last_mut() { top.1 -= 1; }   // this gene fills one slot
    if let Neuron { id } = node.allele {
        let arity = 1 - node.iota as i64;                 // must be ≥ 1 and ≤ genes left, else None
        let depth = match parent { None => 0, Some(p) => out[p].depth.checked_add(1)? };
        // node.depth != depth → None; duplicate id → None; parent None → roots += 1
        // if Some(p): out[p].inputs.push((i, Source::Neuron(id)))
        // out.push(ParsedNeuron { id, index: i, end: 0, depth, parent: parent.map(|p| out[p].id), inputs: vec![] })
        // stack.push((out.len() - 1, arity))
        continue;                                         // a neuron closes after its inputs
    }
    // leaf: top-level → None; iota != 1 → None; Input label ≥ input count → None;
    // node.allele.source()? (NaN → None); out[p].inputs.push((i, source))
    while let Some(&(p, 0)) = stack.last() { out[p].end = i + 1; stack.pop(); }
}
// Some(out) iff stack.is_empty() && roots == output_size
```

- [ ] **Step 4: Implement `is_valid`, `topology_key`, `is_similar` and `from_genome`.**
  - Delete the old `is_valid` in `network.rs`. Its remaining callers (`individual.rs:338`, `individual.rs:482`, `population.rs:331`/`393`) compile unchanged against `&self`.
- [ ] **Step 5: Keep the old mutation test green.**
  - Until Task 5 replaces it, the old per-neuron mutator can add a second `JF(3)` to the example's `N2`. The strict `is_valid` rejects that, and the mutator returns `Err`.
  - In `src/lib.rs`, change the test's `.structural_mutation(0.5, gin, nn_id).unwrap()` to `.unwrap_or((gin, nn_id))`, the tolerance `exploration()` already uses. Task 5 rewrites this line.
- [ ] **Step 6: Run.** `cargo test` Expected: all PASS.
- [ ] **Step 7: Commit.** `git add -A src && git commit -m "feat(cge): genome parser, side-effect-free is_valid, topology key"`

---

### Task 4: The five structural operators

**Files:**
- Modify: `src/cge/structure.rs` (operators and tests)
- Modify: `src/cge/network.rs` (`gen_random_subnetwork`, lines 273–315: the input-subset rule only; signature unchanged)

**Interfaces:**
- Consumes: `parse`, `ParsedNeuron`, `is_valid`, `topology_key` and `from_genome` (Task 3).
- Produces, all `pub(crate)` on `Network<f32>`:
  - Every operator calls `update()` after a successful edit. An operator that doesn't apply leaves the network untouched, and so does one called on a genome `parse()` rejects.
  - `fn add_subnetwork(&mut self, gin: usize, nn_id: usize) -> Option<(usize, usize)>`: returns the new `(gin, nn_id)`. It is `None` when `parse()` fails, when `nn_id` is already a neuron id (a stale counter), or when no neuron's `depth + 1` fits in `u16`.
  - `fn remove_subnetwork(&mut self) -> bool`: shuffles the hidden neuron ids and calls `remove_first_valid_subnetwork`.
  - `fn remove_first_valid_subnetwork(&mut self, ids: &[usize]) -> bool`: tries the ids in order.
  - `fn add_connection(&mut self, gin: usize) -> Option<usize>`: returns the new gin.
  - `fn remove_connection(&mut self) -> bool`.
  - `fn add_bias(&mut self, gin: usize) -> Option<usize>`: returns the new gin.
  - `#[cfg(test)] fn grown(input_count: usize, output_size: usize) -> (Network<f32>, usize, usize)`:
    - starts from `Network::new` and applies 5–10 steps, each a random choice of `add_subnetwork` or `add_connection`;
    - a step whose `add_connection` returns `None` does `add_subnetwork` instead, so every step applies;
    - returns the network with its `(gin, nn_id)`.

The rules for every operator are in the spec ("Structural operators": the shared rules and the five bullets).
- **Validity:** add sub-network, add connection, remove connection and add bias never call `is_valid`. Only remove sub-network does.

What the signatures don't settle:
- **`gen_random_subnetwork`:**
  - Choose the input labels first: keep each with `gen_bool(0.5)`. If none was kept and `input_map` isn't empty, keep one at random. An empty `input_map` still gives a neuron with no inputs, as on master; the operator never gets there, because `parse()` rejects networks with no inputs.
  - Then build the genes with their final gins: the neuron gets `new_neuron_gin`, and the inputs get the following gins in order. There's no provisional gin offset.
  - Neuron weight 0, depth + 1, and random input weights, as today.
- **`add_subnetwork`:** inserts at `P.end`.
- **`add_connection` and `add_bias`:**
  - insert at `T.index + 1`, with weight 0 and iota 1;
  - the depth is `INPUT_NODE_DEPTH_VALUE` for `Input` and `Bias`, and `T.depth + 1` for a jumper;
  - a jumper kind is a candidate only if `T.depth.checked_add(1)` is `Some`.
- **`remove_connection`:** removes a uniformly chosen non-neuron entry of `T.inputs`, found by its genome position, then sets `T.iota += 1`. `T.index` comes before that position, so it stays valid.
- **`remove_first_valid_subnetwork`:** computes every edit on the **original** genome's positions:

```rust
let by_id: FnvHashMap<usize, usize> = /* neuron id → index in `parsed` */;
for &h in ids {
    // H = parsed[by_id[&h]] (skip h if absent); P = parsed[by_id[&H.parent?]]
    // skip if H has no parent or P.inputs.len() < 2
    // keep = [true; len]; delta = [0i32; len]
    // keep[H.index..H.end] = false; delta[P.index] += 1
    // removed = ids of parsed neurons whose index is in H.index..H.end
    // for every surviving neuron T, for (pos, Forward(s) | Recurrent(s)) in T.inputs with s ∈ removed:
    //     keep[pos] = false; delta[T.index] += 1
    // candidate = genome filtered by keep, each kept gene's iota += delta at its original position
    // if candidate.is_valid() → commit, update(), return true
}
false
```

- [ ] **Step 1: Write the failing tests** in `structure.rs`:
  - `operators_at_random_stay_valid`: for each input count in `[1, 4]` and each operator, run 500 times, each on a fresh `grown(inputs, 2)`. Count the applied results per operator.
    - **Add sub-network, add connection, remove connection, add bias:** every applied result passes `is_valid()`.
    - **Add sub-network:** the length grows by exactly `1 + k` with `1 ≤ k ≤ inputs`, and the returned `nn_id` is the old one + 1.
    - **Add connection and add bias:** the length grows by 1. **Remove connection:** it shrinks by 1.
    - **Remove sub-network:** every applied result is valid.
    - **Coverage:** each of the five applies at least once.
  - `remove_subnetwork_cascades_jumpers`:
    - On `N0[I0, N1[I0, N2[I0]], JR(2), JF(2)]` (1 input), `remove_first_valid_subnetwork(&[1])` returns `true`.
    - The result is `N0[I0]` with iota 0, and `neuron_indices_map` equals the `(id, position)` pairs recomputed from the result.
  - `remove_subnetwork_retries_from_original`, on `N0[I0, N2[JR(1)], N1[I0]]`:
    - `remove_first_valid_subnetwork(&[1])` returns `false`, and the genome and `neuron_indices_map` are exactly the original.
    - Then `remove_first_valid_subnetwork(&[1, 2])` returns `true`, and the result's `topology_key()` equals that of `N0[I0, N1[I0]]`.
  - `remove_connection_removes_by_position`: on `N0[N1[I0 (gin 5)], I0 (gin 5)]` (1 input; the only candidate is N0's direct input):
    - `remove_connection()` returns `true`;
    - the result is `N0[N1[I0]]`, N0's iota is 0, and the nested `I0` is still there.
  - `add_subnetwork_with_one_input_connects_it`: on `Network::new(1, 1)`, `add_subnetwork(2, 1)` returns `Some((4, 2))`. The new `N1` has exactly one input, and its weight is 0.
  - `add_subnetwork_rejects_a_stale_nn_id`: on `Network::new(1, 2)` (ids 0 and 1, max gin 4), `add_subnetwork(4, 1)` returns `None`, and the genome is unchanged.
- [ ] **Step 2: Run.** `cargo test --lib structure::` Expected: compile FAIL.
- [ ] **Step 3: Implement** the five operators, `remove_first_valid_subnetwork`, `grown`, and the `gen_random_subnetwork` change.
- [ ] **Step 4: Run.** `cargo test` Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -am "feat(cge): five EANT2 structural operators, valid by construction"`

---

### Task 5: Specimen tuner state and one-operator `structural_mutation`

**Files:**
- Modify: `src/genetic_algorithm/individual.rs`:
  - change: the struct, `new`, `new_from_example`, `_new_from_example_2`, `parametric_mutation`, `structural_mutation`;
  - delete: `roll_the_mutation_wheel`;
  - add: `#[cfg(test)] mod tests`.
- Modify: `src/genetic_algorithm/mutation.rs` (the five-variant enum; delete the `Distribution` impl)
- Modify: `src/cge/network.rs` (delete `find_removable_gin_list`, `gen_random_jumper_connection` and `get_potential_neuron_indices_for_jf_node`)
- Modify: `src/genetic_algorithm/population.rs`. Task 7 rewrites the file, so only two edits here:
  - the `exploration()` call site: `let (g, n) = specimen.structural_mutation(gin, nn_id);`;
  - `new_from_example`'s hard-coded `gin: 11` becomes 13, so the old `exploration()` can't reuse gins 12 and 13 before Task 7.
- Modify: `src/lib.rs` (the `specimen::structural_mutation` test: new signature)
- Modify: `tests/individual.rs` (use constructors instead of struct literals)
- Modify: `examples/playground.rs` (the `structural_mutation` call sites, and the scoring order in `_test_population_selection`; see Step 4)

**Interfaces:**
- Consumes: the Task 4 operators, `topology_key` and `grown`.
- Produces:
  - `#[derive(Clone, Debug, PartialEq)] pub(crate) struct Accepted<T> { params: Vec<(T, T)>, fitness: T }`, holding each gene's `(w, sigma)` in genome order.
  - A new `Specimen` field, `#[serde(skip, default = "Option::default")] accepted: Option<Accepted<T>>`.
    - The explicit `default` keeps serde from adding a `T: Default` bound, which would stop `Population<T>` from deriving `Deserialize`.
    - The field is private, so struct literals outside the module break, as the spec says.
  - `Specimen::new` and both example constructors start with `fitness: f32::NAN` and `accepted: None`.
  - `pub(crate) fn settle(&mut self)`: the spec's four rules, in order, then `self.ann.reset_state()`.
  - `pub(crate) fn exploit(&mut self)`: `settle()`, then `parametric_mutation()` if `accepted.is_some()`.
  - `parametric_mutation()` now also sets `fitness = NAN`. It leaves `accepted` alone.
  - `pub fn structural_mutation(&mut self, gin: usize, nn_id: usize) -> (usize, usize)`:
    - shuffles the five `StructuralMutation` variants and applies the first one that applies;
    - then sets `fitness = NAN` and `accepted = None`;
    - if none applies, it panics with `"no structural operator applies: invalid network or stale nn_id"`.
  - `#[derive(Clone, Copy, Debug)] pub enum StructuralMutation { AddSubNetwork, RemoveSubNetwork, AddConnection, RemoveConnection, AddBias }`.

- [ ] **Step 1: Write the failing tests** in `individual.rs`. Every fixture first sets all of its `w` to 0.5, so `evaluate()` on input `[1.0]` makes the neuron values non-zero.
  - `settle_rules`: start each case from `Specimen::new(1, 1)`.
    - **Dirtying:** right before the `settle()` under test, dirty the specimen with `update_input(&[1.0])` and `evaluate()`, and assert that some neuron value is non-zero. In cases 3–6 that means re-dirtying, since the first `settle()` already reset the values.
    - **Comparison:** compare `w`, `sigma`, fitness and `accepted` field by field, checking a NaN fitness with `is_nan()`.
    - **End state:** every case ends with all neuron values at 0.

    The cases:
    1. **NaN, no accepted state:** `w`, `sigma` and fitness (NaN) are unchanged, and `accepted` stays `None`.
    2. **Fitness 1.0, no accepted state:** accepted, with params equal to the current ones.
    3. **Accepted at 1.0, then `w += 0.5` and `sigma = 0.3` set directly on every gene, then fitness 2.0:** accepted at 2.0, with the new params.
    4. **Same as 3, with fitness 0.5:** `w`, `sigma` and fitness go back to the 1.0 state.
    5. **Same as 3, with fitness set to NaN:** back to the 1.0 state.
    6. **Accepted at −inf, then new `w` on every gene, then scored −inf again (Review Focus 3):** accepted at −inf, with the new params.
  - `parametric_mutation_unscores`: starting from a settled specimen at 1.0, the fitness is NaN after the call, and `accepted` is unchanged.
  - `structural_mutation_applies_one_operator`: 500 calls, each on a fresh `Specimen` whose `ann` is `grown(i, 2)` for `i` in `[1, 4]`. Before each call, set fitness to 1.0 and call `settle()`, so the specimen is scored and has an accepted state. Then compare the topology keys before and after:
    - each result matches exactly one of the spec's three "One operator per call" cases;
    - the returned counters are ≥ the ones passed in;
    - fitness is NaN, and `accepted` is `None`.
- [ ] **Step 2: Run.** `cargo test --lib individual::` Expected: compile FAIL.
- [ ] **Step 3: Implement.** Remove the per-neuron loop. The dispatch:

```rust
let applied = match op {
    AddSubNetwork => self.ann.add_subnetwork(gin, nn_id),
    RemoveSubNetwork => self.ann.remove_subnetwork().then(|| (gin, nn_id)),
    AddConnection => self.ann.add_connection(gin).map(|g| (g, nn_id)),
    RemoveConnection => self.ann.remove_connection().then(|| (gin, nn_id)),
    AddBias => self.ann.add_bias(gin).map(|g| (g, nn_id)),
};
```

- [ ] **Step 4: Port the callers this task breaks.**
  - **`src/lib.rs` test:** `let (g, n) = specimen_mutated.structural_mutation(gin, nn_id);`.
  - **`population.rs` `exploration()`:** as listed above.
  - **`tests/individual.rs`:** build both specimens with `Specimen::new_from_example()`, then assign `ann` and `fitness`.
  - **`examples/playground.rs`:**
    - Each `structural_mutation(pm, gin, nn_id)` becomes `structural_mutation(gin, nn_id)`, with no `unwrap`.
    - The standalone demo's counters start from its genome (13 and 4 for the example) instead of the hard-coded 11.
    - In `_test_population_selection` (the demo `main` runs), move the fitness assignment to after the `exploration()`/`exploitation()` branch, just before `evolve()`.
      - Both calls now leave fitness NaN.
      - The old `evolve()` loops forever when every fitness is NaN.
      - Task 7 replaces this loop.
- [ ] **Step 5: Run.** `cargo test` Expected: all PASS.
- [ ] **Step 6: Commit.** `git commit -am "feat(ga): (1+1) accepted state, settle rules, one-operator structural_mutation"`

---

### Task 6: Crossover dedup, fitter-parent rule, unscored child

**Files:**
- Modify: `src/cge/network.rs`: `crossover` (line 799), `merge_input_subnetworks` (line 983) and `update_weights` (line 1139).
  - `merge_and_update_subnetworks` needs no edit: after the up-front swap it already passes `(fitter, other)`.
  - **Known limit (out of scope):** `recombine_subnetworks` recurses once per tree level, so parents thousands of neurons deep can overflow a test thread's stack. This is master's code, which the spec reuses. Depth grows by at most 1 per generation, so realistic runs stay far below that.
- Modify: `src/genetic_algorithm/individual.rs`:
  - change `crossover`;
  - delete `sort_specimens_genome`;
  - drop the `FnvHashMap` and `Neuron` imports, which become unused.

**Interfaces:**
- Consumes: `Source`, `Allele::source()` (Task 2); `from_genome` (Task 3); the `accepted` field and `settle` (Task 5).
- Produces:
  - `impl Network<f32> { pub(crate) fn first_is_fitter(f1: f32, f2: f32) -> bool }`, in `network.rs`.
    - It's an associated function because `cge::network` is a private module: `individual.rs` can call `Network::first_is_fitter`, but couldn't name a free function there.
    - It implements the spec's "Fitter parent": `if f1.is_nan() { f2.is_nan() } else { f2.is_nan() || f1 >= f2 }`.
  - `Network::crossover(n1, n2, f1, f2) -> Network<f32>`: same signature. If `!Network::first_is_fitter(f1, f2)`, it swaps the two networks first, so from then on network 1 is the fitter one.
  - `Specimen::crossover(a, b) -> Specimen<f32>`: calls `Network::crossover(&a.ann, &b.ann, a.fitness, b.fitness)` directly, and returns `fitness = NAN`, `accepted = None`.

The changes, once network 1 is the fitter one:
- **`merge_input_subnetworks(fitter, other)`:** start with all of the fitter's non-neuron inputs. Add each of the other's non-neuron inputs only if both its gin and its `source()` are new to the list. Then sort by gin. Neurons are merged by gin, as before.
- **`update_weights`:** for every gene, take `w` **and** `sigma` from network 1 when it has that gin, otherwise from network 2. This drops the `fitness_1 >= fitness_2` branch.

- [ ] **Step 1: Write the failing tests** in `individual.rs`. The fixture has 1 input:
  - **Shared part:** `N0(g1)[I0(g2), N1(g3)[I0(g4), N3(g7)[I0(g8)]], N2(g5)[I0(g6), JR3(gA), JF3(g10)]]`.
  - **Parent A:** the shared part, with `gA = 9`, every `w = 0.1` and every `sigma = 0.11`.
  - **Parent B:** the shared part plus `N4(g11)[I0(g12)]` under N0, with `gA = 13`, every `w = 0.2` and every `sigma = 0.22`. B has more neurons.

  The tests:
  - `first_is_fitter_truth_table`, calling `Network::first_is_fitter`:
    - true: `(1.0, 1.0)`, `(1.0, NaN)`, `(NaN, NaN)`, `(1.0, 0.5)`;
    - false: `(NaN, 1.0)`, `(0.5, 1.0)`.

    Today's `f1 >= f2` fails `(1.0, NaN)` and `(NaN, NaN)`.
  - `crossover_dedups_by_source_and_keeps_fitter_genes`:
    - Both fitnesses are 1.0. `settle()` A, so it has an accepted state.
    - `Specimen::crossover(&a, &b)` gives a child where:
      - N2's direct inputs are exactly `{I0 g6, JR3 g9, JF3 g10}`, and N2's iota is −2;
      - every gene whose gin is in A carries A's `w`/`sigma`;
      - `N4` and its `I0` carry B's values;
      - the child `is_valid()`, its fitness is NaN, and `accepted` is `None`.
  - `crossover_takes_the_scored_parent_over_nan`:
    - A's fitness is NaN and B's is 1.0.
    - Run it in **both** argument orders, `Specimen::crossover(&a, &b)` and `Specimen::crossover(&b, &a)`.
      - The raw `Network::crossover` comparator (`>=`) alone gets only the first order right.
      - Today's `Specimen::crossover` gets neither. It moves the bigger parent B first, with its own fitness. Then `1.0 >= NaN` is false, so A's (NaN) weights win both times.
    - Each child must have:
      - N2's `JR3` as B's gin 13, with `w = 0.2` and `sigma = 0.22`;
      - every gene whose gin is in B carrying B's values;
      - `is_valid()` true.
- [ ] **Step 2: Run.** `cargo test --lib individual::` Expected: compile FAIL (`Network::first_is_fitter` is unknown). Against today's crossover, the two crossover tests would fail at runtime: `JR3` appears twice, and the NaN parent's weights win in both orders.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `cargo test` Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -am "fix(crossover): dedup by source key, fitter parent's w and sigma, unscored child"`

---

### Task 7: Population: seeds, children, the new loop

**Files:**
- Modify (rewrite the core): `src/genetic_algorithm/population.rs`, adding `#[cfg(test)] mod tests`.
- Modify: `tests/population.rs` (3-argument `new`; drop `set_s_rank`).
- Modify, a compile-level port only: `examples/basic.rs`, `examples/playground.rs`, `examples/mnist.rs` (Step 4).

**Interfaces:**
- Consumes: `settle`, `exploit`, `structural_mutation` (Task 5); `Specimen::crossover` (Task 6); `topology_key`, `is_similar`, `is_valid` and `from_genome` (Task 3).
- Produces:
  - **Struct fields:** `species`, `generation_counter`, `gin`, `nn_id`, `lambda`, `crossover_rate: f32`. `pm`, `s_rank` and `S_RANK` are gone.
  - **Constructors:** `pub fn new(population_size: usize, input_size: usize, output_size: usize) -> Self` and `pub fn new_from_example(population_size: usize) -> Self`.
    - Both assert `population_size ≥ 2`; `new` also asserts `input_size ≥ 1` and `output_size ≥ 1`.
    - Both set `lambda = population_size / 2`, `crossover_rate = 0.5`, and call `reset_counters()`.
  - `fn reset_counters(&mut self)`, private: `gin` = the max gin over all genomes, and `nn_id` = the max neuron id + 1. For the example genome that gives 13 and 4. Tests call it after swapping in fixtures.
  - **Lambda setters:** `pub fn with_lambda(self, lambda: usize) -> Self` and `pub fn set_lambda(&mut self, lambda: usize) -> &mut Self`.
    - Both assert `lambda ≥ 1`. Today's `lamba <= species.len()` assert is removed, since lambda may exceed N.
  - `pub fn set_crossover_rate(&mut self, rate: f32) -> &mut Self`: asserts `(0.0..=1.0).contains(&rate)`.
  - `pub fn exploitation(&mut self)`: calls `exploit()` on every specimen.
  - `pub fn evolve(&mut self)`: the spec's "Outer loop".
  - `pub fn sort_species_by_fitness(&mut self)`: ascending, NaN first, with a real float comparison.
  - **Private:**
    - `fn select_seeds(species: &[Specimen<f32>], max: usize) -> Vec<usize>`: the chosen indices, in rank order.
    - `fn crossover_child(a: &Specimen<f32>, b: &Specimen<f32>) -> Option<Specimen<f32>>`: `None` when the child is invalid, or longer than `max(len a, len b) + 1 + a.ann.input_map.len()`.
    - `fn make_child(&mut self, seeds: &[Specimen<f32>]) -> Specimen<f32>`.
  - **Deleted:** `exploration`, `selection`, `stochastic_universal_sampling_selection`, `clean_fitness`, `ranking_selection`, `_crossover`, `par_crossover`, `with_s_rank` and `set_s_rank`, plus the `rayon` import if it becomes unused.

`evolve`. Settle comes first. `select_seeds` filters out NaN fitness, then uses a stable sort on fitness descending and genome length ascending, then picks greedily under the two caps:

```rust
self.species.iter_mut().for_each(|s| s.settle());
let n = self.species.len();
if n < 2 || self.species.iter().all(|s| s.fitness.is_nan()) { return; }
let seeds: Vec<_> = Self::select_seeds(&self.species, self.lambda.min(n - 1))
    .into_iter().map(|i| self.species[i].clone()).collect();
let mut keys: HashSet<TopologyKey> = seeds.iter().map(|s| s.ann.topology_key()).collect();
let mut children = Vec::new();
while seeds.len() + children.len() < n {
    let mut child = self.make_child(&seeds);
    for _ in 1..10 {
        if !keys.contains(&child.ann.topology_key()) { break; }
        child = self.make_child(&seeds);
    }
    keys.insert(child.ann.topology_key());
    children.push(child);
}
self.species = seeds.into_iter().chain(children).collect();
self.generation_counter += 1;
```

`make_child`:
- **Crossover:** if there are at least 2 seeds and `thread_rng().gen_bool(f64::from(self.crossover_rate))`, pick 2 distinct seeds with `seq::index::sample` and return `crossover_child(...)` if it is `Some`.
- **Mutation:** otherwise, or on `None`, clone a uniformly chosen seed and call `structural_mutation(self.gin, self.nn_id)`. Store the returned counters in the population, even if `evolve` later redraws that child.

- [ ] **Step 1: Write the failing tests** in `population.rs`.
  - **Notation:** `pop(n, i, o)` stands for `Population::new(n, i, o)`, and fixtures are built with `Network::from_genome`.
  - **Swapped-in fixtures:**
    - after swapping fixture `ann`s into a population, call `reset_counters()` and set every `w` to 0.5, unless the test says otherwise;
    - fixtures in one population share gins for shared genes (`N0` = g1, its `I0` = g2), and every other gene gets its own gin, so crossovers between them stay consistent.
  - **Dirty checks:** wherever a test dirties a specimen before `evolve()` or `exploitation()`, it first asserts that some neuron value is non-zero.
  - `seeds_respect_caps_and_rank`: 1 input, 1 output. The species, with fitness in brackets:
    - `A = N0[I0]` (1.0), and a copy of A (0.9);
    - `N0[I0, B]` (0.8);
    - `N0[I0, JR0]` (0.7);
    - `N0[I0, N1[I0]]` (0.6);
    - `N0[I0, N5[I0]]` (NaN). That's a new neuron-id set, so it would be picked if NaN were not excluded.

    Then `select_seeds(&s, 5) == vec![0, 2, 4]`.
  - `ranking_breaks_exact_ties_by_length_and_handles_infinities` (Review Focus 3):
    - `[1.0, 1.0]`, where index 0 is longer: `select_seeds(&s, 2) == [1, 0]`.
    - `[-inf, +inf, 0.0]` on `N0[I0]`, `N0[I0, N1[I0]]` and `N0[I0, N2[I0]]`: `select_seeds(&s, 3) == [1, 2, 0]`.
    - `sort_species_by_fitness()` on fitnesses `[0.9, 0.1, NaN, -0.5, +inf, -inf]`:
      - the first is NaN (checked with `is_nan()`);
      - the rest are `[-inf, -0.5, 0.1, 0.9, +inf]`.
    - (The −inf settle case lives in Task 5's `settle_rules`, where `accepted` is visible.)
  - `evolve_returns_early_when_nothing_is_scored`:
    - `pop(4, 1, 1)` with 4 distinct structures: `N0[I0]`, `N0[I0, B]`, `N0[I0, N1[I0]]`, `N0[I0, N2[I0]]`. All are NaN, with values made non-zero by `update_input(&[1.0])` and `evaluate()`.
    - After `evolve()`:
      - the same topology keys are in the same order;
      - `generation_counter == 0`;
      - every neuron value is 0.
  - `evolve_settles_a_lone_dirty_specimen`:
    - Take `pop(2, 1, 1)`, then `species.truncate(1)`, and set every `w` to 0.5. Set fitness 1.0, call `settle()`, and snapshot the `(w, sigma)` list and the `topology_key()`.
    - Then, directly on every gene, set `w += 0.5` and `sigma = 0.3`. Set fitness 0.5, and dirty the specimen with `update_input(&[1.0])` and `evaluate()`. Call `evolve()`.
    - Expected:
      - `species.len() == 1`, and its `topology_key()` equals the snapshot;
      - `(w, sigma)` equals the snapshot, and fitness is 1.0;
      - all values are 0;
      - `generation_counter == 0`.
  - `recurrent_state_is_reset`:
    - `pop(2, 1, 1)`, with both `ann`s set to `N0[I0, JR0]`, α = 0, every weight 1 and input 1.
    - The scorer works in place: `s.fitness = s.evaluate()[0]`, which gives 1 from a clean state and 2 from a dirty one.
    - Score both, then `evolve()`:
      - `species[0]` still has `JumpRecurrent{source_id: 0}`;
      - re-scoring it in place gives exactly `species[0].fitness`.
    - Then dirty `species[0]` and call `exploitation()`: every value is 0.
  - `crossover_child_length_limit` (1 input, so the limit is +2):
    - **Fixtures:**
      - `P = N0(g1)[I0(g2), N1(g3)[I0(g4)]]` and `Q = N0(g1)[I0(g2), N2(g5)[I0(g6)]]`, 4 genes each;
      - `P' = P` with `B(g7)` on N1, and `Q' = Q` with `B(g8)` on N2, 5 genes each.
    - **At the limit:** `crossover_child(&P, &Q)` is `Some`, of length 6 (= 4 + 2).
    - **Over the limit:** `crossover_child(&P', &Q')` is `None`. Its union has 8 genes against a limit of 5 + 2 = 7.
    - **Through `make_child`:** on a population whose `species` are `[P', Q', P, Q]`, call `reset_counters()` (giving gin 8 and `nn_id` 3) and `set_crossover_rate(1.0)`. Then:
      - **Fallback:** `make_child(&[P', Q'])` returns a valid, unscored child of length ≤ 7, whose topology key differs from both P' and Q'. The union would be 8, so this proves it's a mutation child and not a clone.
      - **Kept union:** `make_child(&[P, Q])` returns the 6-gene union, which contains both `N1` and `N2`.
  - `counters_never_reuse_a_gin` (Review Focus 5):
    - `new_from_example(8)`. Assert `gin == 13` and `nn_id == 4`.
    - Before the loop, fill a ledger `HashMap<usize, (Allele, Option<usize>)>` (gin → allele and parent neuron id) from the initial genomes.
    - Then 20 cycles: `exploitation()`, fitness 0 for all, then `evolve()`. After each cycle:
      - every specimen `is_valid()`;
      - `gin` and `nn_id` never decrease;
      - every gin not yet in the ledger is greater than the population's `gin` before that `evolve()`. Add it to the ledger;
      - every gin already in the ledger has the same allele and parent as recorded.
  - `best_fitness_never_decreases`: `pop(10, 2, 1)` with a deterministic, clone-based scorer (−MSE on 5 fixed points). Over 50 cycles of exploitation → score → `evolve()`, `species[0].fitness` never decreases.
  - `growth_is_bounded` (the spec's "Growth bound", 100 generations):
    - fitness = genome length, `pop(20, 4, 2)`, k = 1;
    - on every call, `max_len_after ≤ max_len_before + 5`.
  - `constant_fitness_never_grows_seeds` (spec "Constant-fitness check", 300 generations):
    - The seeds are the leading non-NaN specimens after `evolve()`.
    - The seed count reaches 10 = `min(lambda, N−1)`.
    - From then on, the count stays 10, and the sorted seed lengths never increase elementwise.
  - `evolve_without_scoring_keeps_accepted_weights` (Review Focus 1):
    - `pop(6, 2, 1)`, score all at 1.0, `evolve()`.
    - Snapshot each leading seed's `(w, sigma)`, then call `exploitation()`. Assert that each seed's fitness is now NaN and that some of its `(w, sigma)` differ from the snapshot, so a proposal really was made.
    - Call `evolve()` with no scoring. Expected: the seeds at the front have the snapshot params and fitness 1.0.
  - `wide_network_evolves` (Review Focus 2): `pop(4, 784, 10)`, 3 cycles with fitness 0 and crossover on. Every specimen `is_valid()`, and `max_len_after ≤ max_len_before + 785`.
  - `shrunk_population_refills` (Review Focus 4):
    - `pop(20, 1, 1)`, then `truncate(3)`. Swap in `N0[I0]`, `N0[I0, N1[I0]]` and `N0[I0, N2[I0]]`, scored 1.0, 0.9 and 0.8, then `evolve()`.
    - Expected: `species.len() == 3`; exactly 2 leading scored seeds (indices 0 and 1 of the old order); then 1 NaN child.
  - `crossover_rate_bounds`: `set_crossover_rate(1.5)` and `set_crossover_rate(f32::NAN)` panic (`#[should_panic]`, one test each).
- [ ] **Step 2: Run.** `cargo test --lib population::` Expected: compile FAIL.
- [ ] **Step 3: Implement**, and update `tests/population.rs`.
- [ ] **Step 4: Port the examples so they build.** This is mechanical: Task 8 rewrites `basic.rs`'s main loop. In every example:
  - use 3-argument `new` and 1-argument `new_from_example`;
  - drop `with_s_rank` and `set_s_rank`;
  - replace every `exploration()` with the loop: `exploitation()` every cycle, then score, then `evolve()` every k cycles.
  - Example-specific changes:
    - **`mnist.rs`:** delete the pre-loop `population.exploration()` (line 171).
    - **`playground.rs`:**
      - Where a demo evolves without assigning fitness (`_dev_population`, `_test_population_crossover`), assign it before `evolve()`, or `evolve()` would return early forever. Use the printed output's first value in `_dev_population`, and 0.0 in `_test_population_crossover`.
      - `_test_population_crossover`'s population size goes from 2 to 4, since with 2 the `N − 1` cap leaves one seed and crossover can never run.
    - **`basic.rs`:**
      - `init_population` drops its `mutation_probability` parameter, and its two call sites follow.
      - `_basic`'s custom loop calls `parametric_mutation()` on every specimen every cycle, instead of switching to `exploitation()`.
- [ ] **Step 5: Run.** `cargo test` Expected: all PASS. Then run `cargo test --release --lib population::` once, and note its time in the task report.
- [ ] **Step 6: Commit.** `git commit -am "feat(ga): EANT2 outer loop with ranked seeds, capped diversity, one-change children"`

---

### Task 8: `basic.rs` benchmark loop and README

**Files:**
- Modify: `examples/basic.rs`, `README.md`

**Interfaces:**
- Consumes: the Task 7 public API.

- [ ] **Step 1: Rewrite `basic.rs`'s `test_exploitation_correctness_on_basic_equation`.**
  - **Setup:** population 20, inputs 2, output 1, k = 50, 200 generations. Each cycle runs exploitation → score → `evolve()` every 50 cycles.
  - **Scorer:** master's formula, unchanged:
    - `let score = 100.0 * compute_specimen_score(specimen);`, where `compute_specimen_score` runs on a clone and returns the MSE;
    - if `!score.is_finite() || score >= 999.0`, use `999.0`;
    - `fitness = -score`.
  - **Log line:** after each `evolve()`, print:

    ```text
    gen {g:>4} best_fitness {species[0].fitness:.6} best_error {-species[0].fitness:.6} best_len {l} mean_len {m:.1} max_len {x} us_per_score {a:.1} us_per_evolve {b:.1}
    ```

    - µs per score is the scoring time over the last 50 cycles divided by the number of scores.
    - µs per evolve is the time of that one `evolve()` call.
  - **Gate:** if `species[0].fitness` is not finite, or is `< prev_best`, print the generation and both values to stderr, then `std::process::exit(1)`.
  - **End:** print `final best_error {e:.6}`, where `best_error` is 100 × MSE of the best accepted specimen. Keep the existing render export.
- [ ] **Step 2: Update the README.**
  - Both snippets use the 3-argument `new`. The usage snippet uses the spec's user loop: `exploitation()` → score every specimen → `evolve()` every k cycles.
  - Add three notes:
    - use k ≥ 2;
    - scores must stay comparable from one cycle to the next;
    - saving right after `evolve()` loses nothing, while saving mid-cycle may drop the accepted baseline.
  - Remove "mutation probability".
- [ ] **Step 3: Run.** `cargo test && cargo build --examples` Expected: both succeed (the spec's first "Done when" gate). Then `cargo run --release --example basic > /tmp/basic.log 2>&1; s=$?; tail -3 /tmp/basic.log; echo "exit $s"`. Expected: a `final best_error` line, then `exit 0`.
- [ ] **Step 4: Commit.** `git commit -am "docs/examples: basic.rs benchmark loop and README for the exploitation/evolve loop"`

---

### Task 9: Real-task runs and report

**Files:** none committed.

- [ ] **Step 1: Run the master baseline** in its own worktree, while nothing else heavy is running. The build comes first, so it doesn't count against the timeout:

```bash
if git worktree add ../fp-master master; then
  ( cd ../fp-master && cargo build --release --example basic && : > /tmp/master_basic_status.txt \
    && for r in 1 2 3 4 5; do timeout 1800 target/release/examples/basic > /tmp/master_basic_$r.log 2>&1; echo "run $r exit $?" >> /tmp/master_basic_status.txt; done ) \
    || echo "master baseline build failed"
  git worktree remove --force ../fp-master
fi
```

  - For each run, record the last `best RMSE` line, or the last cycle reached if the 30-minute timeout hit.
  - Master's figure is 100 × MSE, and it is the best of the *current cycle's* weights, not the best accepted so far. Say so in the report.
- [ ] **Step 2: Run the new version 5 times**, recording each exit code and stopping at the first failed gate:

```bash
cargo build --release --example basic \
  && for r in 1 2 3 4 5; do target/release/examples/basic > /tmp/new_basic_$r.log 2>&1; s=$?; echo "run $r exit $s"; [ $s -eq 0 ] || { echo "STOPPED: run $r failed"; break; }; done \
  || echo "build failed"
```

  Expected: all 5 runs `exit 0`.
- [ ] **Step 3: Report.**
  - **Per run:**
    - the curves of best fitness, best length and mean/max length;
    - the per-generation curves of µs per score and µs per evolve, with gen 1 versus gen 200 as a summary.
  - **Comparison:** the median `final best_error` next to master's median. Only runs that completed all 200,000 scores count.
  - **Any failed gate:** report its generation and values, and don't change any default (Global Constraints).

---

## Execution notes

- Tasks run in order 1 → 9. Every task needs the one before it, because they share `network.rs`, `individual.rs` and their interfaces.
- Task 9 runs the master baseline and the new runs one after the other, each with nothing else heavy running, so CPU contention doesn't skew how far master gets or the µs timings.
- `cargo test`, which also builds the examples, passes at the end of every task.
