//! Private versioned persistence format (`FLPG\x01`) and structural invariant validators.
//!
//! Public types do not derive `serde::Serialize` or `serde::Deserialize`, so neither `serde` nor
//! `postcard` is exposed in the public API and every save/load passes through symmetric validation.

use crate::cge::{Allele, Network, Node};
use crate::error::{GenResult, serialization_error};
use crate::genetic_algorithm::{Population, Specimen};
use fnv::{FnvHashMap, FnvHashSet};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// 6-byte magic + format version (`0x01`) + kind (`'S'` = Specimen, `'P'` = Population).
const SPECIMEN_HEADER: &[u8; 6] = b"FLPG\x01S";
const POPULATION_HEADER: &[u8; 6] = b"FLPG\x01P";

/// Wire-format allele enum (v1).
///
/// Postcard encodes enum variants by discriminant index: new variants in future versions must only
/// be appended at the end, never reordered or removed.
#[derive(Serialize, Deserialize)]
enum AlleleV1 {
    Neuron { id: usize },
    Input { label: usize },
    JumpForward { source_id: usize },
    JumpRecurrent { source_id: usize },
    Bias,
}

impl From<Allele> for AlleleV1 {
    fn from(a: Allele) -> Self {
        match a {
            Allele::Neuron { id } => AlleleV1::Neuron { id },
            Allele::Input { label } => AlleleV1::Input { label },
            Allele::JumpForward { source_id } => AlleleV1::JumpForward { source_id },
            Allele::JumpRecurrent { source_id } => AlleleV1::JumpRecurrent { source_id },
            Allele::Bias => AlleleV1::Bias,
        }
    }
}

impl From<AlleleV1> for Allele {
    fn from(a: AlleleV1) -> Self {
        match a {
            AlleleV1::Neuron { id } => Allele::Neuron { id },
            AlleleV1::Input { label } => Allele::Input { label },
            AlleleV1::JumpForward { source_id } => Allele::JumpForward { source_id },
            AlleleV1::JumpRecurrent { source_id } => Allele::JumpRecurrent { source_id },
            AlleleV1::Bias => Allele::Bias,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct NodeV1 {
    allele: AlleleV1,
    gin: usize,
    w: f32,
    iota: i32,
    value: f32,
    depth: u16,
}

impl From<&Node<f32>> for NodeV1 {
    fn from(n: &Node<f32>) -> Self {
        NodeV1 {
            allele: n.allele.into(),
            gin: n.gin,
            w: n.w,
            iota: n.iota,
            value: n.value,
            depth: n.depth,
        }
    }
}

impl From<NodeV1> for Node<f32> {
    fn from(n: NodeV1) -> Self {
        Node {
            allele: n.allele.into(),
            gin: n.gin,
            w: n.w,
            iota: n.iota,
            value: n.value,
            depth: n.depth,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct NetworkV1 {
    genome: Vec<NodeV1>,
    input_map: Vec<f32>,
    output_size: usize,
    alpha: f32,
}

impl From<&Network<f32>> for NetworkV1 {
    fn from(net: &Network<f32>) -> Self {
        NetworkV1 {
            genome: net.genome.iter().map(NodeV1::from).collect(),
            input_map: net.input_map.clone(),
            output_size: net.output_size,
            alpha: net.alpha,
        }
    }
}

impl From<NetworkV1> for Network<f32> {
    fn from(net: NetworkV1) -> Self {
        Network {
            genome: net.genome.into_iter().map(Node::from).collect(),
            input_map: net.input_map,
            output_size: net.output_size,
            alpha: net.alpha,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct SpecimenV1 {
    ann: NetworkV1,
    fitness: f32,
}

impl From<&Specimen<f32>> for SpecimenV1 {
    fn from(s: &Specimen<f32>) -> Self {
        SpecimenV1 {
            ann: NetworkV1::from(&s.ann),
            fitness: s.fitness,
        }
    }
}

impl From<SpecimenV1> for Specimen<f32> {
    fn from(s: SpecimenV1) -> Self {
        let mut specimen = Specimen::fresh(Network::from(s.ann));
        specimen.fitness = s.fitness;
        specimen
    }
}

#[derive(Serialize, Deserialize)]
struct PopulationV1 {
    species: Vec<SpecimenV1>,
    generation_counter: usize,
    gin: usize,
    nn_id: usize,
    lambda: usize,
    crossover_rate: f32,
    max_tuning_steps: usize,
}

impl From<&Population<f32>> for PopulationV1 {
    fn from(p: &Population<f32>) -> Self {
        PopulationV1 {
            species: p.species.iter().map(SpecimenV1::from).collect(),
            generation_counter: p.generation_counter,
            gin: p.gin,
            nn_id: p.nn_id,
            lambda: p.lambda,
            crossover_rate: p.crossover_rate,
            max_tuning_steps: p.max_tuning_steps,
        }
    }
}

/// Validates a single [`Network<f32>`] against all structural, activation, and counter-boundary
/// invariants.
pub(crate) fn validate_network(net: &Network<f32>) -> GenResult<()> {
    if !(net.alpha.is_finite() && net.alpha >= 0.0) {
        return Err(serialization_error(format!(
            "invalid network alpha: {}",
            net.alpha
        )));
    }
    if !net.is_valid() {
        return Err(serialization_error("invalid network genome structure"));
    }
    let mut gins: FnvHashSet<usize> = FnvHashSet::default();
    for node in &net.genome {
        if !node.w.is_finite() {
            return Err(serialization_error(format!(
                "non-finite weight {} on gene GIN {}",
                node.w, node.gin
            )));
        }
        if !node.value.is_finite() {
            return Err(serialization_error(format!(
                "non-finite cached value {} on gene GIN {}",
                node.value, node.gin
            )));
        }
        if !gins.insert(node.gin) {
            return Err(serialization_error(format!(
                "duplicate GIN {} within a single genome",
                node.gin
            )));
        }
        if let Allele::Neuron { id } = node.allele
            && id == usize::MAX
        {
            return Err(serialization_error(
                "neuron id must be strictly less than usize::MAX",
            ));
        }
    }
    Ok(())
}

/// Validates a single [`Specimen<f32>`] symmetrically on save and load.
pub(crate) fn validate_specimen(specimen: &Specimen<f32>) -> GenResult<()> {
    validate_network(&specimen.ann)
}

/// Validates that a slice of networks forms a mutually compatible innovation group:
/// - Every individual network passes [`validate_network`].
/// - Shared `input_size`, `output_size`, and ordered root (output) neuron GINs.
/// - Consistent GIN ledger: any shared GIN maps to the same `(Allele, parent_neuron_id)`.
/// - Unique `neuron_id -> (gin, parent_neuron_id)` bijection across the group.
/// - Acyclic global `neuron_id -> parent_neuron_id` graph (guarantees crossover cannot cycle).
///
/// Returns `(max_gin, max_neuron_id)` on success.
fn validate_network_group(networks: &[&Network<f32>]) -> GenResult<(usize, usize)> {
    let first = networks
        .first()
        .ok_or_else(|| serialization_error("empty network group"))?;
    let expected_inputs = first.input_size();
    let expected_outputs = first.output_size();
    let mut expected_root_gins: Option<Vec<usize>> = None;

    let mut gin_ledger: FnvHashMap<usize, (Allele, Option<usize>)> = FnvHashMap::default();
    let mut neuron_ledger: FnvHashMap<usize, (usize, Option<usize>)> = FnvHashMap::default();
    let mut max_gin: usize = 0;
    let mut max_neuron_id: usize = 0;

    for &net in networks {
        validate_network(net)?;
        if net.input_size() != expected_inputs || net.output_size() != expected_outputs {
            return Err(serialization_error(format!(
                "inconsistent network dimensions: expected ({expected_inputs}, {expected_outputs}), got ({}, {})",
                net.input_size(),
                net.output_size()
            )));
        }

        let parsed = net
            .parse()
            .ok_or_else(|| serialization_error("network genome failed to parse"))?;

        let mut root_gins = Vec::with_capacity(expected_outputs);
        for neuron in &parsed {
            let gene = &net.genome[neuron.index];
            max_gin = max_gin.max(gene.gin);
            max_neuron_id = max_neuron_id.max(neuron.id);

            if neuron.parent.is_none() {
                root_gins.push(gene.gin);
            }

            if let Some(&existing) = gin_ledger.get(&gene.gin) {
                if existing != (gene.allele, neuron.parent) {
                    return Err(serialization_error(format!(
                        "conflicting GIN {} across population",
                        gene.gin
                    )));
                }
            } else {
                gin_ledger.insert(gene.gin, (gene.allele, neuron.parent));
            }

            if let Some(&existing) = neuron_ledger.get(&neuron.id) {
                if existing != (gene.gin, neuron.parent) {
                    return Err(serialization_error(format!(
                        "conflicting neuron id {} mapping across population",
                        neuron.id
                    )));
                }
            } else {
                neuron_ledger.insert(neuron.id, (gene.gin, neuron.parent));
            }

            for &(pos, _) in &neuron.inputs {
                let input_gene = &net.genome[pos];
                if input_gene.is_neuron() {
                    continue;
                }
                max_gin = max_gin.max(input_gene.gin);
                let entry = (input_gene.allele, Some(neuron.id));
                if let Some(&existing) = gin_ledger.get(&input_gene.gin) {
                    if existing != entry {
                        return Err(serialization_error(format!(
                            "conflicting GIN {} across population",
                            input_gene.gin
                        )));
                    }
                } else {
                    gin_ledger.insert(input_gene.gin, entry);
                }
            }
        }

        match &expected_root_gins {
            None => expected_root_gins = Some(root_gins),
            Some(expected) if expected != &root_gins => {
                return Err(serialization_error(
                    "inconsistent root output neuron GINs across population",
                ));
            }
            Some(_) => {}
        }
    }

    // Verify global neuron parent graph is acyclic in O(N) using 3-color DFS caching:
    // 0 = unvisited, 1 = visiting (on current path), 2 = verified acyclic.
    let mut state: FnvHashMap<usize, u8> =
        FnvHashMap::with_capacity_and_hasher(neuron_ledger.len(), Default::default());
    let mut path = Vec::new();
    for &start_id in neuron_ledger.keys() {
        if state.get(&start_id).copied().unwrap_or(0) != 0 {
            continue;
        }
        path.clear();
        let mut current = Some(start_id);
        while let Some(id) = current {
            match state.get(&id).copied().unwrap_or(0) {
                2 => break,
                1 => {
                    return Err(serialization_error(
                        "cycle detected in population neuron parent graph",
                    ));
                }
                _ => {
                    state.insert(id, 1);
                    path.push(id);
                    current = neuron_ledger.get(&id).and_then(|&(_, parent)| parent);
                }
            }
        }
        for id in &path {
            state.insert(*id, 2);
        }
    }

    Ok((max_gin, max_neuron_id))
}

/// Returns whether two networks satisfy the shared innovation-history invariants required for
/// [`Network::crossover`] to succeed without panicking or cycling.
pub(crate) fn parents_compatible_for_crossover(a: &Network<f32>, b: &Network<f32>) -> bool {
    validate_network_group(&[a, b]).is_ok()
}

/// Validates population configuration and cross-specimen innovation invariants, returning
/// `(max_gin, max_neuron_id)`.
fn validate_population_core(population: &Population<f32>) -> GenResult<(usize, usize)> {
    if population.species.len() < 2 {
        return Err(serialization_error(
            "population must contain at least 2 specimens",
        ));
    }
    if population.lambda < 1 {
        return Err(serialization_error("population lambda must be >= 1"));
    }
    if !(0.0..=1.0).contains(&population.crossover_rate) {
        return Err(serialization_error(format!(
            "population crossover_rate {} must be in [0.0, 1.0]",
            population.crossover_rate
        )));
    }
    if population.max_tuning_steps < 1 {
        return Err(serialization_error(
            "population max_tuning_steps must be >= 1",
        ));
    }

    let networks: Vec<&Network<f32>> = population.species.iter().map(|s| &s.ann).collect();
    validate_network_group(&networks)
}

/// Validates a loaded [`Population<f32>`], including persisted counter bounds.
pub(crate) fn validate_population(population: &Population<f32>) -> GenResult<()> {
    let (max_gin, max_neuron_id) = validate_population_core(population)?;

    if population.gin < max_gin {
        return Err(serialization_error(format!(
            "population gin counter {} is below genome max GIN {max_gin}",
            population.gin
        )));
    }
    if population.nn_id <= max_neuron_id {
        return Err(serialization_error(format!(
            "population nn_id counter {} is not above genome max neuron id {max_neuron_id}",
            population.nn_id
        )));
    }

    Ok(())
}

fn encode_with_header<T: Serialize>(header: &[u8; 6], value: &T) -> GenResult<Vec<u8>> {
    let payload = postcard::to_stdvec(value)
        .map_err(|err| serialization_error(format!("serialization failed: {err}")))?;
    let mut out = Vec::with_capacity(header.len() + payload.len());
    out.extend_from_slice(header);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode_with_header<'a, T: Deserialize<'a>>(
    expected_header: &[u8; 6],
    bytes: &'a [u8],
) -> GenResult<T> {
    if bytes.len() < expected_header.len() || &bytes[..expected_header.len()] != expected_header {
        return Err(serialization_error(
            "unsupported or corrupt save file header (note: pre-1.0 v0.3.0 files are not compatible)",
        ));
    }
    let payload = &bytes[expected_header.len()..];
    match postcard::take_from_bytes(payload) {
        Ok((value, [])) => Ok(value),
        Ok(_) => Err(serialization_error(
            "unexpected trailing bytes in save file",
        )),
        Err(err) => Err(serialization_error(format!("deserialization failed: {err}"))),
    }
}

pub(crate) fn save_specimen(specimen: &Specimen<f32>, file_path: &Path) -> GenResult<()> {
    validate_specimen(specimen)?;
    let bytes = encode_with_header(SPECIMEN_HEADER, &SpecimenV1::from(specimen))?;
    crate::ensure_parent_dir(file_path)?;
    std::fs::write(file_path, bytes)?;
    Ok(())
}

pub(crate) fn load_specimen(file_path: &Path) -> GenResult<Specimen<f32>> {
    let bytes = std::fs::read(file_path)?;
    let dto: SpecimenV1 = decode_with_header(SPECIMEN_HEADER, &bytes)?;
    let specimen = Specimen::from(dto);
    validate_specimen(&specimen)?;
    Ok(specimen)
}

pub(crate) fn save_population(population: &Population<f32>, file_path: &Path) -> GenResult<()> {
    let (max_gin, max_neuron_id) = validate_population_core(population)?;
    let mut dto = PopulationV1::from(population);
    // If a compatible evolved specimen from the same lineage was placed via `species_mut()`
    // before calling `evolve()`, persist synced counters so the saved file always reloads cleanly.
    dto.gin = dto.gin.max(max_gin);
    dto.nn_id = dto.nn_id.max(max_neuron_id + 1);
    let bytes = encode_with_header(POPULATION_HEADER, &dto)?;
    crate::ensure_parent_dir(file_path)?;
    std::fs::write(file_path, bytes)?;
    Ok(())
}

pub(crate) fn load_population(file_path: &Path) -> GenResult<Population<f32>> {
    let bytes = std::fs::read(file_path)?;
    let dto: PopulationV1 = decode_with_header(POPULATION_HEADER, &bytes)?;
    let species: Vec<Specimen<f32>> = dto.species.into_iter().map(Specimen::from).collect();
    let population = Population::from_parts(
        species,
        dto.generation_counter,
        dto.gin,
        dto.nn_id,
        dto.lambda,
        dto.crossover_rate,
        dto.max_tuning_steps,
    );
    validate_population(&population)?;
    Ok(population)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cge::genes::{i, n};
    use crate::error::ErrorKind;

    /// Real `v0.3.0` postcard bytes of `Specimen::new_from_example()`, captured at tag `v0.3.0`
    /// (`91b05b3`).
    const V0_3_SPECIMEN: &[u8] = &[
        1, 2, 11, 0, 0, 1, 154, 153, 25, 63, 205, 204, 204, 61, 1, 0, 0, 0, 0, 0, 0, 1, 2, 205,
        204, 76, 63, 205, 204, 204, 61, 1, 0, 0, 0, 0, 1, 0, 3, 7, 102, 102, 102, 63, 205, 204,
        204, 61, 1, 0, 0, 0, 0, 2, 1, 0, 8, 205, 204, 204, 61, 205, 204, 204, 61, 2, 0, 0, 0, 0,
        231, 7, 1, 1, 9, 205, 204, 204, 62, 205, 204, 204, 61, 2, 0, 0, 0, 0, 231, 7, 1, 1, 3, 0,
        0, 0, 63, 205, 204, 204, 61, 2, 0, 0, 0, 0, 231, 7, 0, 2, 4, 205, 204, 76, 62, 205, 204,
        204, 61, 5, 0, 0, 0, 0, 1, 2, 3, 13, 154, 153, 153, 62, 205, 204, 204, 61, 2, 0, 0, 0, 0,
        2, 1, 0, 5, 51, 51, 51, 63, 205, 204, 204, 61, 2, 0, 0, 0, 0, 231, 7, 1, 1, 6, 205, 204,
        76, 63, 205, 204, 204, 61, 2, 0, 0, 0, 0, 231, 7, 3, 0, 12, 205, 204, 76, 62, 205, 204,
        204, 61, 2, 0, 0, 0, 0, 2, 2, 0, 0, 128, 63, 0, 0, 128, 63, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 4, 1, 1, 0, 0, 3, 2, 2, 6, 1, 0, 0, 128, 63, 0, 0, 192, 127,
    ];

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "fluffy_penguin_ser_{}_{}.flpg",
            std::process::id(),
            name
        ))
    }

    #[test]
    fn rejects_v0_3_specimen_and_cross_kind_files() {
        let p = temp_path("v03");
        std::fs::write(&p, V0_3_SPECIMEN).unwrap();
        let err = Specimen::load_from_file(&p).unwrap_err();
        assert!(matches!(err.kind(), ErrorKind::Serialization(_)));
        let err = Population::load_from_file(&p).unwrap_err();
        assert!(matches!(err.kind(), ErrorKind::Serialization(_)));

        // A valid specimen file cannot be loaded as a population and vice versa.
        Specimen::new(2, 1).save_to_file(&p).unwrap();
        assert!(matches!(
            Population::load_from_file(&p).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));
        Population::with_seed(2, 2, 1, 1).save_to_file(&p).unwrap();
        assert!(matches!(
            Specimen::load_from_file(&p).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn rejects_neuron_id_usize_max_on_specimen_and_population() {
        let mut s = Specimen::new(1, 1);
        s.ann = Network::from_genome(vec![n(usize::MAX, 1, 1, 0), i(0, 2)], 1, 1);
        assert!(matches!(
            validate_specimen(&s).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));

        let dto = SpecimenV1::from(&s);
        let bytes = encode_with_header(SPECIMEN_HEADER, &dto).unwrap();
        let path = temp_path("max_id_spec");
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            Specimen::load_from_file(&path).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));
        let _ = std::fs::remove_file(&path);

        // Also reject Neuron { id: usize::MAX } inside a saved Population file.
        let pop_dto = PopulationV1 {
            species: vec![SpecimenV1::from(&s), SpecimenV1::from(&s)],
            generation_counter: 0,
            gin: 2,
            nn_id: usize::MAX,
            lambda: 1,
            crossover_rate: 0.5,
            max_tuning_steps: 10,
        };
        let pop_bytes = encode_with_header(POPULATION_HEADER, &pop_dto).unwrap();
        let pop_path = temp_path("max_id_pop");
        std::fs::write(&pop_path, pop_bytes).unwrap();
        assert!(matches!(
            Population::load_from_file(&pop_path).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));
        let _ = std::fs::remove_file(&pop_path);
    }

    #[test]
    fn rejects_non_finite_weights_and_values_symmetrically() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut s = Specimen::new(1, 1);
            s.ann.genome[0].w = bad;
            assert!(matches!(
                validate_specimen(&s).unwrap_err().kind(),
                ErrorKind::Serialization(_)
            ));

            let bytes = encode_with_header(SPECIMEN_HEADER, &SpecimenV1::from(&s)).unwrap();
            let path = temp_path("non_finite_w");
            std::fs::write(&path, bytes).unwrap();
            assert!(matches!(
                Specimen::load_from_file(&path).unwrap_err().kind(),
                ErrorKind::Serialization(_)
            ));
            let _ = std::fs::remove_file(&path);
        }

        let mut s = Specimen::new(1, 1);
        s.ann.genome[0].value = f32::NAN;
        assert!(matches!(
            validate_specimen(&s).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));
    }

    #[test]
    fn save_population_syncs_counters_when_compatible_later_champion_is_injected() {
        let mut pop = Population::with_seed(4, 2, 1, 99);
        pop.set_max_tuning_steps(2);
        let save_gen1 = temp_path("gen1_pop");
        for s in pop.species_mut() {
            s.fitness = 1.0;
        }
        pop.evolve();
        pop.save_to_file(&save_gen1).unwrap();

        // Keep evolving so counters and genomes advance further in the same lineage.
        for _ in 0..5 {
            for s in pop.species_mut() {
                s.fitness = s.ann().genome().len() as f32;
            }
            pop.evolve();
        }
        let champ = pop.species()[0].clone();

        // Inject the later champion from the same run back into the earlier saved population.
        let mut earlier = Population::load_from_file(&save_gen1).unwrap();
        earlier.species_mut()[3] = champ;
        let save_merged = temp_path("gen1_with_champ");
        earlier
            .save_to_file(&save_merged)
            .expect("compatible champion from same lineage must save cleanly");
        let reloaded = Population::load_from_file(&save_merged)
            .expect("saved population with synced counters must reload cleanly");
        assert_eq!(reloaded.species()[3].ann(), earlier.species()[3].ann());

        let _ = std::fs::remove_file(&save_gen1);
        let _ = std::fs::remove_file(&save_merged);
    }

    #[test]
    fn rejects_neuron_id_gin_mismatch_and_parent_cycle_on_load() {
        // Parent A: N0(g1) -> N1(g3) -> N2(g5) -> I0(g6)
        // Parent B: N0(g1) -> N2(g7) -> N1(g8) -> I0(g9)
        // Individually valid trees, distinct GINs, but Neuron id 1 and 2 map to different GINs
        // and form a cycle if merged.
        let mut a = Specimen::new(1, 1);
        a.ann = Network::from_genome(
            vec![n(0, 1, 2, 0), i(0, 2), n(1, 3, 1, 1), n(2, 5, 1, 2), i(0, 6)],
            1,
            1,
        );
        let mut b = Specimen::new(1, 1);
        b.ann = Network::from_genome(
            vec![n(0, 1, 2, 0), i(0, 2), n(2, 7, 1, 1), n(1, 8, 1, 2), i(0, 9)],
            1,
            1,
        );
        assert!(a.ann.is_valid() && b.ann.is_valid());
        assert!(!parents_compatible_for_crossover(&a.ann, &b.ann));

        let pop_dto = PopulationV1 {
            species: vec![SpecimenV1::from(&a), SpecimenV1::from(&b)],
            generation_counter: 1,
            gin: 10,
            nn_id: 3,
            lambda: 1,
            crossover_rate: 0.5,
            max_tuning_steps: 100,
        };
        let bytes = encode_with_header(POPULATION_HEADER, &pop_dto).unwrap();
        let path = temp_path("cycle_pop");
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            Population::load_from_file(&path).unwrap_err().kind(),
            ErrorKind::Serialization(_)
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_evolve_save_succeeds_at_highest_accepted_counter_values() {
        let max_id = usize::MAX - 1;
        let mut a = Specimen::new(1, 1);
        a.ann = Network::from_genome(vec![n(max_id, usize::MAX - 1, 1, 0), i(0, usize::MAX)], 1, 1);
        a.fitness = 1.0;
        let mut b = a.clone();
        b.fitness = 0.5;

        let pop_dto = PopulationV1 {
            species: vec![SpecimenV1::from(&a), SpecimenV1::from(&b)],
            generation_counter: usize::MAX,
            gin: usize::MAX,
            nn_id: usize::MAX,
            lambda: 1,
            crossover_rate: 0.5,
            max_tuning_steps: 10,
        };
        let path = temp_path("max_counters");
        let bytes = encode_with_header(POPULATION_HEADER, &pop_dto).unwrap();
        std::fs::write(&path, bytes).unwrap();

        let mut loaded = Population::load_from_file(&path).expect("highest valid values load");
        loaded.set_seed(7);
        for s in loaded.species_mut() {
            s.fitness = 1.0;
        }
        // Evolve must not panic even though every counter is at usize::MAX.
        loaded.evolve();
        assert_eq!(loaded.generation(), usize::MAX);

        // The evolved population must still save and reload cleanly.
        let path2 = temp_path("max_counters_after_evolve");
        loaded.save_to_file(&path2).expect("evolved all-max population saves");
        let reloaded = Population::load_from_file(&path2).expect("reloads cleanly");
        assert_eq!(reloaded.generation(), usize::MAX);
        assert_eq!(reloaded.species().len(), 2);

        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&path2);
    }
}
