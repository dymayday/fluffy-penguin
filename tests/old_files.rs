//! Files written by older versions must still load.

extern crate fluffy_penguin;

use fluffy_penguin::genetic_algorithm::Specimen;

#[test]
/// `specimen_master.bc` is `Specimen::new_from_example()` saved by master (ff9fe3e).
fn master_specimen_file_loads_and_evaluates() {
    let mut s = Specimen::load_from_file("tests/fixtures/specimen_master.bc");
    s.update_input(&[0.5, -0.25]);
    assert_eq!(s.evaluate(), vec![-0.060_303_263]);
    // The second pass reads the JR's previous output.
    assert_eq!(s.evaluate(), vec![-0.062_616_84]);
}
