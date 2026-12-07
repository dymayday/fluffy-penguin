//! Individuals tests

extern crate fluffy_penguin;

#[cfg(test)]
mod individual {
    use fluffy_penguin::cge::Network;
    use fluffy_penguin::genetic_algorithm::Specimen;

    #[test]
    fn crossover() {
        // Let's build the 2 Specimen from the paper's example.
        let mut spe1 = Specimen::new_from_example();
        spe1.ann = Network::<f32>::_build_parent1_from_example();
        spe1.fitness = 1.0;

        let mut spe2 = Specimen::new_from_example();
        spe2.ann = Network::<f32>::_build_parent2_from_example();
        spe2.fitness = 0.0;

        let _child = Specimen::crossover(&spe1, &spe2);
    }
}
