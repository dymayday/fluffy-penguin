# EANT2 structure search (project 1 of 3): design

Date: 2026-12-07. Crate: `fluffy-penguin` (Rust 2018, `rand` 0.6, `rayon`, `bincode`).

## Why

Over long runs, the genome grows exponentially and each evaluation gets slower and slower. There are three causes:
- Structural mutation rolls `pm` once per neuron, so bigger networks get more mutations (`individual.rs:166`).
- Every `evolve()` replaces the whole population with union crossovers, so each child is at least as big as its larger parent (`population.rs:180`, `network.rs:983`).
- Nothing ever removes structure. Sub-network removal doesn't exist, and connection removal stops at the first child neuron (`network.rs:781`).

The owner wants two things: **long runs that stay fast**, and **a faithful EANT2**. That work is split into three projects, done in order, each with its own PR:
1. **Structure search** (this document).
2. CMA-ES weight tuning.
3. Pruning based on the CMA-ES covariance.

This document covers project 1 only.

## What the papers say

**Primary source:** Siebel, Bötel and Sommer 2009, "Efficient Neural Network Pruning during Neuro-Evolution" (`doc/EANT2 with prune …2009.pdf`), §III.A, Fig. 3 and §IV.
- **The loop:** create minimal structures → tune each structure's weights → remove duplicate structures → select seeds by rank, comparing structures only → build the new population by mutation ("crossover optional") → repeat.
- **Selection** is rank-based and greedy. It keeps at most 1 copy of a structure and at most 2 "similar" structures. Similar means "derived from another by only changing connections, not adding neurons".
- **Operators:** "adding or removing a random subnetwork, adding or removing a random connection and adding a random bias". New hidden neurons connect to about 50% of the inputs; the exact share and which inputs are both random.
- **§IV (text next to Fig. 4):** over long runs, network size "slowly decreases". Neurons are added from time to time, but mostly connections get removed, and "the smaller network [is] selected … if the fitness stayed the same".

**Secondary source:** the 2008 chapter (`doc/EANT2 - …CIMI2008.pdf`).
- §3.3: new genes start at weight 0, so they don't disturb the network.
- §4.2: new parameters need a large step size.
- §4.1 and §5.2: both experiments ran with crossover disabled.

## Goals

- **No compounding genome growth.** Each generation, the longest genome can grow by at most one sub-network's worth.
- **The outer loop follows Fig. 3:** seeds are kept, children are added, duplicate seeds are removed, and seed diversity is capped.
- **All five 2009 operators exist**, and none of them ever produces an invalid genome.
- **Crossover** stays available and is **on by default** (the owner's call).
- **Weight tuning and structure search become separate steps.** Selection never ranks a network by a score earned with weights it no longer has.

## Non-goals (later projects or out of scope)

- CMA-ES (project 2) and pruning (project 3).
- Having the library call a fitness function. In project 1 the user keeps writing `specimen.fitness` (the owner's call).
- These are also out of scope:
  - a seedable RNG;
  - allocations inside `evaluate()`;
  - a switch to turn recurrent connections off;
  - unrelated cleanups: the `Specimen::new_from_example` size swap, the fixed `/tmp` path in tests, weak old tests.
- Treating isomorphic structures with different neuron ids as duplicates.

## Anti-goals (failure even if it "works")

- Compounding growth: the longest genome growing by more than one sub-network's worth per generation, or seeds growing when fitness is constant.
- The library rewriting the user's fitness values (today `clean_fitness` shifts them in place).
- An invalid genome reaching the population, or validation hanging or changing the network it checks.
- Saved `Specimen`, `Network` or `Node` files failing to load.

## Constraints

- No new dependencies.
- **Old files:** they load and evaluate. Using them as input to evolution is unsupported, because they may fail the stricter `is_valid`. For example, today's code can save two identical JRs on one neuron.
- **Breaking the public API is accepted.** Breaking the `Population` file format is accepted too (my call: populations are run state, while individuals are the artifacts worth keeping). `Specimen`, `Network` and `Node` files written by today's code must still load.
- **Minimal code.** Reuse what exists (`parametric_mutation`, `gen_random_subnetwork`, `Network::crossover`, `is_valid`), and delete what the new loop replaces.

## Approaches

**Overall plan.** The owner picked option A:
- **A. Full EANT2 in three projects (chosen).** Structure search, then CMA-ES, then pruning. It's the only option that gives both fast long runs and a faithful EANT2.
- **B. EANT2 shape on the current optimiser,** pruning by the smallest |weight|. It's smaller, but not faithful: the paper's pruning relies on CMA-ES correlations.
- **C. Structure search only.** Long runs get fast, but there's no CMA-ES and no pruning.

**Who calls the fitness function.** The owner picked option A:
- **A. The user keeps scoring (chosen).** The loop splits into `exploitation()` (try new weights), user scoring, and `evolve()` every k cycles (the structure step). It stays close to today's code and gives full control. Project 2 may change the API again.
- **B. The user passes a fitness closure and the library runs both loops.** The API breaks only once and misuse is impossible, but specimens can't be scored against each other.

**Crossover.** The papers' experiments disabled it, and its union merge grows genomes. The owner chose **on by default**, settable, with 0 meaning off.

## Design

### The user's loop (new contract)

```rust
let mut population = Population::new(20, 2, 1);      // size, inputs, outputs
for cycle in 0.. {
    population.exploitation();                         // new weights to try
    for s in population.species.iter_mut() {
        s.fitness = score(s);                          // higher is better
    }
    if (cycle + 1) % 50 == 0 {
        population.evolve();                           // EANT2 structure step
    }
}
```

- Score every specimen after every `exploitation()`.
- Scores must stay comparable from one cycle to the next. Changing the task data, the opponents, or a network setting such as `alpha` mid-run leaves the accepted scores stale.
- Call `evolve()` every k cycles. k is the user's choice.
  - With k = 1, a child gets no weight proposal before its first selection: it is judged on its inherited weights only.
  - Use k ≥ 2 so each new structure gets at least one proposal before that decision.
  - The tests use k = 1 on purpose, because they only check the selection bounds.
- Both `exploitation()` and `evolve()` reset every specimen's recurrent state (all neuron `value`s set to 0). Every try is then scored from the same starting state, whether the scorer evaluates in place or on a clone (as `basic.rs` does).

### Definitions used below

- **Source key** of a direct input gene: `Input(label)`, `JF(source id)`, `JR(source id)`, or `Bias`.
- **Duplicate edge:** two direct inputs of the same neuron with the same source key. `JF(S)` and `JR(S)` are different keys.
- **Topology key** of a network has two parts:
  - the ordered list of root (output) neuron ids;
  - for each neuron id, the sorted list of its direct inputs, written as source keys plus `Neuron(child id)`.

  It ignores gin, weight, sigma, value and gene order. Two networks have **the same structure** exactly when their topology keys are equal.
- **Similar:** two networks with the same set of neuron ids. Neuron ids come from a global counter, so this tracks "only connections changed". It's a stand-in for the paper's ancestry rule (my call). Two neurons with identical connections that were added independently get different ids, so their networks are not merged.
- **Input count:** always `ann.input_map.len()`, never `Specimen.input_size`. For `new_from_example`, `Specimen.input_size` is wrong: it says 1 while the network has 2 inputs, and fixing it stays out of scope.
- **Output count:** always `ann.output_size`, never `Specimen.output_size`. `new_from_example` gets that one wrong too.
- **Single-op growth:** the most one operator can add, `1 + input count` genes (an added sub-network).
- **Fitter parent:** a non-NaN fitness beats NaN, and a higher fitness beats a lower one. On equal fitness, or when both are NaN, the first argument counts as fitter.

### Inner loop: `exploitation()`, a placeholder until project 2

Each specimen runs a (1+1) evolution strategy built on the existing `parametric_mutation`.
- **Accepted state.** A specimen remembers its accepted state: every gene's `w` and `sigma`, plus the fitness they earned.
  - The accepted state is `#[serde(skip)]`, so the file format doesn't change.
  - It takes part in `PartialEq`, so tests compare `.ann` instead.
- **`exploitation()`, for each specimen:**
  1. **Settle the last try,** checking these rules in order:
     1. Fitness is NaN: restore the accepted state (`w`, `sigma` and fitness) if there is one, otherwise do nothing. A NaN score is never accepted.
     2. No accepted state: save the current `w`, `sigma` and fitness as the accepted state.
     3. Fitness ≥ the accepted fitness: save the current state as the accepted state.
     4. Otherwise: restore the accepted state.

     Then reset the recurrent state. Settling always ends with a reset.
  2. **Propose.** If the specimen has an accepted state, call `parametric_mutation()`. A specimen without one is left alone, so its inherited weights get scored first.
- `evolve()` runs step 1 for every specimen first. Selection then only sees accepted fitness, and every specimen leaves `evolve()` with a clean recurrent state.
- `Specimen::parametric_mutation()` sets fitness to NaN itself and leaves the accepted state alone. A direct call can therefore never carry a stale score into selection.
- These start with fitness NaN and no accepted state: `Specimen::new`, `new_from_example`, every child, and any specimen changed by a public `structural_mutation` or `Specimen::crossover` call.
- **Step size of new genes.** `Node::new` defaults `sigma` to 0.1, for every gene, including the initial genomes (my call, from 2008 §4.2). Today it is `LEARNING_RATE_THRESHOLD`, which stays the floor. A 1e-4 step would leave new zero-weight genes, and the initial weights, practically frozen.

This tuner is known to be weak, because self-adaptive step sizes behave poorly in a (1+1) strategy. Project 2 replaces it.

### Outer loop: `evolve()`

1. Settle every specimen's last try (inner loop step 1). This step always runs. If N < 2, or no specimen is scored after it, `evolve()` returns right there: it doesn't replace `species` and doesn't increment `generation_counter`.
2. **Rank the scored specimens** (fitness not NaN): fitness descending, then shorter genome first, then current order.
   - "Equal fitness" means exactly equal, with no tolerance. The paper says the smaller network was selected "if the fitness stayed the same"; reading that as exact float equality is this project's choice. A tolerance could rank a slightly worse but smaller network above the best one and break "best fitness never decreases".
   - **Honest effect:** with this placeholder tuner on continuous fitness, exact ties are rare. Project 1 will therefore seldom shrink networks through ties; project 3's pruning is the dedicated shrinking step.
3. **Pick seeds greedily from the top of that ranking.** The population size N is `species.len()` at call time, and at most `min(lambda, N − 1)` seeds are picked.
   - Skip a specimen with the same structure as a picked seed (at most 1 copy).
   - Skip a specimen when 2 picked seeds are already similar to it (at most 2 similar in total).
4. **Fill up to N with children.**
   - **Crossover child.** With probability `crossover_rate`, and only when there are at least 2 seeds, a child is the crossover of two distinct seeds picked at random.
     - If the result is invalid, or longer than its longer parent plus the single-op growth, make a mutation child instead.
     - This length limit is my call. It keeps crossover limited to close relatives, so a union can never add more than one mutation could, and it makes the growth bound below exact.
   - **Mutation child.** Otherwise, a child is a seed picked uniformly with **exactly one** structural operator applied. One operator per child is a design choice. The 2008 chapter lists "structural mutation: enabled with a probability of 0.5" and says it "operates only on neuron genes", but doesn't say whether that is per neuron or per child. Reading it per neuron, as master does, causes compounding growth. The 2009 paper wants each new element tested "before other structural modifications are applied", which favours one change at a time.
   - **No duplicates.** A child with the same structure as a seed or an earlier child is redrawn. After 10 tries the last one is kept. The diversity caps apply to seeds, not to children.
   - **Children come only from seeds,** never from an earlier child. That holds for fallbacks and redraws too.
5. The population becomes the seeds (in rank order) followed by the children. `generation_counter += 1`. After `evolve()`, `species[0]` is the best accepted specimen.

Gen 0 is all copies of the minimal structure, so it collapses to 1 seed plus mutation children. That's expected.

**`lambda`.** It defaults to population size / 2. `set_lambda` and `with_lambda` assert `lambda ≥ 1`. Constructors assert population size ≥ 2, inputs ≥ 1 and outputs ≥ 1. If the population size changes later (`shrink_to`, or replacing `species`), the `min(lambda, N − 1)` rule above keeps `evolve()` safe.

**Counters.**
- After construction, the gin counter is the largest gin in the initial genomes, and `nn_id` is the largest neuron id + 1.
- This fixes `new_from_example`, which starts at gin 11 although the example genome already uses gins 12 and 13.
- Every allocation bumps the counters, even for a candidate that is later discarded, so a gin or neuron id is never reused.

### Structural operators

**How an operator is picked.** Each mutation child draws one operator uniformly from the five, without replacement, until one applies. If none applies, it panics: that means the input network was invalid, or a stale `nn_id` was passed.

**Rules for every operator.**
- A new non-neuron gene has iota 1. A new neuron with m inputs has iota 1 − m.
- A new non-neuron gene's depth is `INPUT_NODE_DEPTH_VALUE` for an `Input` or a `Bias`, and the target's depth + 1 for a jumper, as today.
- New gins come from the population's counter, and new neuron ids from `nn_id`.
- A neuron whose depth + 1 doesn't fit in `u16` (`checked_add(1)` fails) can't be a parent for add sub-network, or a target for a new jumper.
- **Valid by construction:** add sub-network, add connection, remove connection and add bias produce valid genomes without any `is_valid` filter. Only remove sub-network checks `is_valid` and retries (see below).
- **Refresh the cache:** every successful edit calls `update()`, so `neuron_indices_map` never lists a deleted neuron.

**The five operators.**
- **Add sub-network.**
  - Pick a random neuron P and add a new hidden neuron under P, placed as today at the end of P's sub-genome.
  - The new neuron gets weight 0 and depth = P.depth + 1.
  - Each network input is connected with probability 0.5, with at least 1 input. Input weights are random in [-1, 1], as today.
  - P.iota -= 1.
  - This replaces the hardcoded `len / 2` (`network.rs:287`), which gives 0 inputs when the network has 1 input.
- **Remove sub-network.**
  - Pick a random hidden neuron H (depth > 0). Skip any H whose parent has only 1 input before copying anything, because removing it can never be valid.
  - Delete H's whole contiguous sub-genome. H's parent gets iota += 1.
  - Then delete every JF or JR anywhere whose source was a deleted neuron, and add 1 to the iota of each removed jumper's parent.
  - If the result is invalid (a neuron left with no inputs, for example), try another H. Every try starts from the original genome, and only a valid candidate is committed. If none works, the operator doesn't apply.
- **Add connection.**
  - Pick a random neuron T that has at least one candidate.
  - Pick a kind uniformly among the kinds that have a candidate for T, then a source uniformly:
    - **Input:** an input label not directly connected to T.
    - **Forward (JF):** a neuron S with depth(S) > depth(T), not a direct child of T, and with no `JF(S)` on T yet.
    - **Recurrent (JR):** any neuron S, T included, with no `JR(S)` on T yet.
  - The new gene has weight 0 and goes right after T's gene. T.iota -= 1.
  - The depth rule keeps forward paths acyclic, because depth strictly decreases along every forward edge.
  - A JR from any depth matches today's behaviour and the CGE paper (§2.1: "arbitrary depths").
- **Remove connection.**
  - Pick a random neuron T that has at least 2 inputs and at least 1 direct input that is not a neuron.
  - Remove one of those inputs, chosen uniformly. It is identified by its position in T's parsed direct inputs, not by its gin. T.iota += 1.
  - Child neurons are never removed here; that's what remove sub-network does.
  - This replaces `find_removable_gin_list`, which returned gins and stopped at the first child neuron. The new lookup returns the positions of T's removable direct inputs and skips over child sub-genomes. The `len() > 1` check (`individual.rs:281`) becomes "T has at least 2 inputs".
- **Add bias.**
  - Pick a random neuron with no `Bias`. Insert a `Bias` gene with weight 0 right after it. iota -= 1.

**Public mutation.** `Specimen::structural_mutation(gin, nn_id) -> (gin, nn_id)` applies exactly one operator and returns the updated counters.
- There's no `Result`: add sub-network always applies to a valid network.
- **Preconditions:**
  - the network passes `is_valid`, which requires at least 1 input and 1 output;
  - `gin` is at least every gin in it, and `nn_id` is greater than every neuron id in it;
  - the counters have room for one more mutation. Overflow isn't handled.
- **Innovations belong to the population.** Only the population's own `evolve()` adds new structure to genomes in `species`. A standalone caller owns its counters, and must share them across every specimen it plans to cross. Mutating a resident specimen with separate counters can reuse a gin, and is unsupported.
- The specimen then starts as unscored (see the inner loop).

### The Bias gene

- `Allele::Bias` is appended **at the end** of the enum, after `NaN`, so bincode variant indices don't change.
- It evaluates to `w`, a constant input of 1.
- It's handled in `evaluate`, `Display` ("B"), `render_to_dot`, `pretty_print`, and the removable-input lookup.
- A neuron has at most one bias. Initial networks have none.

### Crossover (on by default)

- It reuses `Network::crossover`: shared and disjoint genes are aligned by gin, and iota is recomputed from each neuron's merged inputs (`network.rs:1067`).
- **Change 1, dedup by source key.** In each neuron's merged inputs, two genes with the same source key collapse into one:
  - if both parents have the edge under different gins, keep the fitter parent's gene;
  - otherwise keep the one gene that exists.

  For every gene in the child, not only the deduplicated ones, `w` and `sigma` come from the fitter parent (see Definitions) when it has that gin, otherwise from the other parent. `update_weights` uses that rule and copies `sigma` as well as `w`. Today's `fitness_1 >= fitness_2` (`network.rs:1167`) picks the wrong parent when one of them is NaN.
- **Precondition:** both parents share one innovation history, meaning they come from the same population's constructors and operators. A neuron then has the same parent in every genome that contains it. Replacing `species` with genomes from another run is unsupported.
- **Change 2:** `Specimen::crossover` returns an unscored child (fitness NaN, no accepted state). Today it sets fitness to 0.0.
- **Change 3:** `Specimen::crossover` calls `Network::crossover` directly. `sort_specimens_genome` is deleted, since it has no other caller.
  - It swaps the parents whenever the second has more neurons, which would break the "first argument wins a tie" rule.
  - `Network::crossover` keys everything by gin, so it doesn't need the reordering.
  - Dropping it also drops an `is_valid` evaluation and a panicking `assert!` from every crossover.
- **The growth limit** sits in `evolve()` step 4.
- **New setter:** `set_crossover_rate(&mut self, rate: f32) -> &mut Self`. It asserts `(0.0..=1.0).contains(&rate)`, which also rejects NaN. The default is 0.5 (my call; the papers give no number). 0 turns crossover off.

### Validity: `is_valid(&self)`

- **No side effects.** It no longer mutates the network.
- **Structural checks, run first:**
  - **Sizes:** `output_size ≥ 1`, and the input count is at least 1.
  - **The genome parses** left to right as exactly `output_size` complete trees, with no genes left over:
    - every tree is rooted at a neuron;
    - a neuron's arity is 1 − iota, computed in i64. It must be at least 1, and no larger than the number of genes left;
    - every non-neuron gene is a leaf with iota 1;
    - every `Input(label)` has `label <` the input count;
    - there is no `Allele::NaN`.
  - **Depths:** roots are at depth 0, and each child neuron's stored depth is its parent's depth + 1, compared without overflow (`checked_add`).
  - **Neuron ids** are unique.
  - **Jumpers:** every jumper's source neuron exists, and every JF source is deeper than its target.
  - **No duplicate edges:** no neuron has two inputs with the same source key.

  These checks reject malformed iotas and cyclic forward jumpers before `evaluate()` could loop on them.
- **Evaluation check:** evaluate a clone with all inputs set to 1.0, and expect `output_size` outputs.
- **Output:** it returns `false` silently. Failed candidates are a normal path now, so it must not print.

### API changes (breaking)

- **Constructors:**
  - `Population::new(population_size, input_size, output_size)` and `new_from_example(population_size)` drop the mutation probability, and `pm` is removed.
  - `new_from_example` takes its counters from the genome and uses the default `lambda`.
- **The loop:** `exploitation()` and `evolve()` take the meanings above. `exploration()` is removed, because new structures are now made inside `evolve()`.
- **Removed,** because the new selection replaces them:
  - SUS selection, `ranking_selection` and `clean_fitness`;
  - `par_crossover` and `_crossover`;
  - `s_rank`, `with_s_rank` and `set_s_rank`;
  - `Network::find_removable_gin_list`, replaced by the position-based lookup.
- **`lambda`:** `set_lambda` and `with_lambda` now set the maximum number of seeds, with the bounds above.
- **Added:** `set_crossover_rate`.
- **`Specimen::structural_mutation(gin, nn_id) -> (gin, nn_id)`:** one operator, no `pm`, no `Result`.
- **Deleted:** `Specimen::sort_specimens_genome`.
- **`Specimen` gets a new field,** so struct literals outside the module break. `tests/individual.rs` changes to use a constructor.
- **`neuron_map` stops growing with the run.** `update_network_attributes` no longer resizes `neuron_map` to the largest neuron id + 1 (`network.rs:503`).
  - Nothing reads its contents.
  - The ids come from a counter that keeps rising for the whole run, so every clone of every network kept getting slower even at a fixed genome size.
  - The field stays, for file compatibility.
- **`sort_species_by_fitness`** compares floats properly (today `fitness as i32` truncates). It stays ascending, with NaN first.
- **Checkpoints:**
  - Saving right after `evolve()` loses nothing. At that point the seeds' accepted state equals their current state, and the children are unscored.
  - Saving mid-cycle may drop the accepted baseline: after loading, the next settle accepts the loaded weights and fitness.
- **Callers updated:** `README.md`, `examples/basic.rs`, `examples/playground.rs`, `examples/mnist.rs`, `src/lib.rs` (the `specimen::structural_mutation` test), `tests/individual.rs` and `tests/population.rs` move to the new API and must build.

## Done when

1. `cargo test` and `cargo build --examples` pass.

2. **Unit tests**, each pinning one behaviour:
   - **Topology key:** equality ignores gin, weight and gene order, and root order is part of the key.
   - **Seeds:**
     - the caps (1 copy, 2 similar);
     - only scored specimens become seeds;
     - **Early return**, tested on two fixtures:
       - a population where nothing is scored;
       - a single "dirty" specimen: a rejected try with changed `w` and `sigma`, plus non-zero neuron values.

       After `evolve()` on each:
       - the same structures stay in the same order;
       - `generation_counter` is unchanged;
       - the dirty specimen is back to its accepted `w`, `sigma` and fitness;
       - every neuron value is 0.
   - **Ranking:** NaN is excluded, and the smaller genome wins an exact tie.
   - **Settle rules:** all four, including NaN with no accepted state.
   - **Recurrent reset:**
     - **Fixture:** `N0[I0, JR0]`, with α = 0 (identity), unit weights, input 1 and an in-place scorer. It scores 1 from a clean state and 2 from a dirty one.
     - The test asserts the JR is still on `species[0]` after `evolve()`.
     - Re-scoring `species[0]` then gives exactly `species[0].fitness`.
     - `exploitation()` also clears a dirty state.
   - **Operators, at random:**
     - **Setup:** each of the five is called directly, at least 500 times per input count (1 and 4). Each call works on a network grown by at least 5 random add-sub-network or add-connection steps.
     - **No hidden filter:** add sub-network, add connection, remove connection and add bias build their results without any `is_valid` filter, and the test asserts that every result they return passes `is_valid`. Only remove sub-network may build an invalid candidate and retry.
     - **Coverage:** each of the five applies at least once.
   - **One operator per call:**
     - **Setup:** at least 500 random `structural_mutation` calls on grown networks. The test compares each result with its input by topology key.
     - **Pass:** each result matches exactly one of these:
       - the same neuron-id set, with the total number of direct inputs (bias included) changed by exactly ±1;
       - exactly one new neuron and none removed, with total inputs = before + 1 + the new neuron's own input count;
       - neurons removed and none added, where the removed ids are exactly one original sub-tree. The only inputs lost are that sub-tree's attachment to its parent and the jumpers whose source was a removed id. No surviving neuron gains an input.
   - **Operators, scripted:**
     - remove sub-network on a fixture deletes the sub-genome and the jumpers pointing into it. Afterwards `neuron_indices_map` equals the ids and positions recomputed from the resulting genome;
     - remove sub-network on `N0[I0, N2[JR(1)], N1[I0]]`, forced to try `N1` first, then `N2`. Removing `N1` would also remove `JR(1)` and leave `N2` without inputs, so that try fails, and the second try starts again from the original genome. Expected result: `N0[I0, N1[I0]]`;
     - remove connection on a fixture where a terminal input sits after a child neuron, and a nested terminal shares the selected input's gin. Only the selected direct input is removed.
   - **`is_valid`:** it returns `false` without hanging on each of these fixtures, and leaves inputs and neuron values unchanged:
     - a cyclic JF (`N0`, `JF(0)`);
     - bad iotas (`N0, N2, I0, N1, JF(2)` with the JF's iota at 2);
     - an input at the top level;
     - an out-of-range input label.

     On a valid network with inputs other than 1.0 and non-zero neuron values, it returns `true` and leaves both unchanged.
   - **Bias:** evaluation.
   - **Crossover dedup fixture:** equal fitness, the first parent has fewer neurons, and the parents have visibly different `w` and `sigma`. Checks:
     - the first parent's gene is kept (gin, `w`, `sigma`);
     - `JF(S)` and `JR(S)` on one neuron both stay;
     - the iota is right.
   - **Crossover length limit:** on the helper that builds a crossover child, with scripted parents:
     - a union longer than its longer parent plus the single-op growth falls back to a mutation child;
     - a union exactly at the limit is kept.
   - **Counters:** `new_from_example` followed by mutations never reuses a gin.
   - **`neuron_map`:** after `update()`, a small genome with a neuron id of 1,000,000 has a `neuron_map` whose size doesn't depend on that id.
   - **Old files:** a `Specimen` bincode file written by today's master loads and evaluates to the same output. The fixture is committed.
   - **Best fitness:** with a deterministic fitness, the best accepted fitness never decreases across 50 `evolve()` calls.

3. **Growth bound** (unit test, deterministic).
   - **Setup:**
     - fitness = genome length, which rewards growth;
     - 4 inputs, 2 outputs, population 20, k = 1, 100 generations.
   - **Pass:** on every `evolve()` call, the longest genome after the call is at most the longest before it, plus the single-op growth (5 genes here).
   - Per-neuron `pm` or unbounded union crossover would break this.

4. **Constant-fitness check** (unit test, deterministic).
   - **Setup:** every specimen gets fitness 0; 4 inputs, 2 outputs, population 20, k = 1, 300 generations.
   - **Seeds:** right after `evolve()`, the seeds are the scored specimens at the front of `species`.
   - **Pass, two parts:**
     - `evolve()` reaches `min(lambda, N − 1)` seeds within the 300 generations. This is asserted, so the test can't pass without checking anything.
     - From then on, it keeps that many, and the seeds' sorted lengths never increase, element by element, from one generation to the next.
   - **Why this holds:** the previous seeds are still candidates and still satisfy the caps. The caps (1 per structure, 2 per similar group, at most `lambda` in total) form a laminar matroid, so greedy picking by length always finds a set at least as short, element by element.

5. **Real task** (`basic.rs`, 5 runs): population 20, k = 50, 200 generations.
   - **Budget:** 200k specimen scores (one score is 100 network evaluations), the same as today's `basic.rs` (100 × 2000).
   - **Log after each `evolve()`:**
     - best accepted fitness (`species[0].fitness`) and that specimen's genome length;
     - the population's mean and max genome length;
     - µs per specimen score, and µs per `evolve()` call, measured separately.
   - **Gate, every run:** best accepted fitness never decreases.
   - **Report, not gates:**
     - the size and time curves;
     - the median final error next to master's `basic.rs` at the same budget. The weight tuner is a placeholder until project 2.

6. **If a gate fails, stop and report the numbers.** Don't tune the defaults (crossover rate, operator choice, `lambda`) to make a gate pass.

## Left to the builder

- Names, and where helpers live.
- How the accepted state is stored.
- Whether loops use rayon.
- Test helper shapes.
- How operator applicability is computed.
- Any detail not fixed above that doesn't change behaviour.
