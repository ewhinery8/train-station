//! Seed cases for basic indexing and indexed assignment.
//!
//! Seeds are nonuniform so a reversed or transposed gradient map cannot pass,
//! and one case seeds `-0` because the index family routes samples without
//! arithmetic. Positive steps only: ATen rejects the others, and the
//! independent oracle covers them in its own tests.

use crate::contract::{IndexValidation, SetIndexValidation, ValidationOperation};
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_families::compose::{
    OMIT, axis_cases, offset_line, spec_words, transposed_matrix,
};
use crate::correctness::seed_graphs::{packed, packed_one, packed_pair};
use crate::{Fixture, ValidationError};

const GRID: [f32; 12] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0];
const RAMP: [f32; 4] = [1.0, 2.0, 3.0, 4.0];

pub(in crate::correctness) fn index_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = IndexValidation::contract();
    let line = [0.0, 1.0, 2.0, 3.0, 4.0];
    let mut cases = axis_cases(
        contract,
        index_names("step_two"),
        (
            &packed_one("input", &[5], &line)?,
            &[1.0; 3],
            spec_words(&[[1, OMIT, OMIT, 2]]),
        ),
    );
    let cube: Vec<f32> = (0..24).map(|value| value as f32).collect();
    cases.extend(axis_cases(
        contract,
        index_names("ellipsis"),
        (
            &packed_one("input", &[2, 3, 4], &cube)?,
            &[1.0; 6],
            spec_words(&[[2, 0, 0, 0], [0, -1, 0, 0]]),
        ),
    ));

    let grid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    cases.extend(axis_cases(
        contract,
        index_names("newaxis"),
        (
            &packed_one("input", &[2, 3], &grid)?,
            &[1.0; 6],
            spec_words(&[[1, OMIT, OMIT, 1], [3, 0, 0, 0], [1, OMIT, OMIT, 1]]),
        ),
    ));
    cases.extend(axis_cases(
        contract,
        index_names("empty"),
        (
            &packed_one("input", &[4], &RAMP)?,
            &[],
            spec_words(&[[1, 1, 1, 1]]),
        ),
    ));
    cases.extend(axis_cases(
        contract,
        index_names("nonuniform"),
        (
            &packed_one("input", &[3, 4], &GRID)?,
            &RAMP,
            spec_words(&[[1, 1, OMIT, 1], [1, OMIT, OMIT, 2]]),
        ),
    ));
    cases.extend(axis_cases(
        contract,
        index_names("negative_zero_seed"),
        (
            &packed_one("input", &[4], &RAMP)?,
            &[-0.0, -0.0],
            spec_words(&[[1, 1, 3, 1]]),
        ),
    ));
    cases.extend(axis_cases(
        contract,
        index_names("rank_zero"),
        (
            &packed_one("input", &[3], &[7.0, 8.0, 9.0])?,
            &[2.5],
            spec_words(&[[0, -2, 0, 0]]),
        ),
    ));

    let (base, view) = transposed_matrix("input", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])?;
    cases.extend(axis_cases(
        contract,
        index_names("transposed_base"),
        (
            &Fixture::new(vec![base], vec![view]),
            &RAMP,
            spec_words(&[[1, 1, 3, 1], [1, 0, 2, 1]]),
        ),
    ));
    cases.extend(axis_cases(
        contract,
        index_names("offset_base"),
        (&offset_line()?, &[3.0, 5.0], spec_words(&[[1, 1, 4, 2]])),
    ));
    cases.extend(crate::correctness::cases::tracked_views::cases("index"));

    Ok(cases)
}

pub(in crate::correctness) fn set_index_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = SetIndexValidation::contract();
    let replaced = packed_pair((&[4], &[0.0, 1.0, 2.0, 3.0]), (&[2], &[10.0, 20.0]))?;
    let mut cases = axis_cases(
        contract,
        set_names("replace"),
        (&replaced, &RAMP, spec_words(&[[1, 1, 3, 1]])),
    );

    let broadcast = packed_pair(
        (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (&[2], &[7.0, 8.0]),
    )?;
    cases.extend(axis_cases(
        contract,
        set_names("broadcast"),
        (
            &broadcast,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            spec_words(&[[1, OMIT, OMIT, 1], [1, 1, OMIT, 1]]),
        ),
    ));

    let leading_one = packed_pair((&[4], &RAMP), (&[1], &[9.0]))?;
    cases.extend(axis_cases(
        contract,
        set_names("leading_one"),
        (&leading_one, &RAMP, spec_words(&[[0, 2, 0, 0]])),
    ));

    let leading_ones = packed_pair((&[4], &RAMP), (&[1, 1, 2], &[8.0, 9.0]))?;
    cases.extend(axis_cases(
        contract,
        set_names("leading_ones"),
        (&leading_ones, &RAMP, spec_words(&[[1, 1, 3, 1]])),
    ));
    cases.extend(axis_cases(
        contract,
        set_names("negative_zero_seed"),
        (&replaced, &[-0.0; 4], spec_words(&[[1, 1, 3, 1]])),
    ));

    let (base, view) = transposed_matrix("base", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])?;
    let (value, tensor) = single_value("value", &[7.0, 8.0])?;
    cases.extend(axis_cases(
        contract,
        set_names("transposed_base"),
        (
            &Fixture::new(vec![base, value], vec![view, tensor]),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            spec_words(&[[1, 1, OMIT, 1]]),
        ),
    ));
    // F64, half and complex destinations: forward and VJP, exact bytes, both operands tracked.
    cases.extend(crate::correctness::cases::set_index_typed::cases());

    Ok(cases)
}

fn index_names(scenario: &str) -> (&str, &str, &str) {
    ("index", "index_view", scenario)
}

fn set_names(scenario: &str) -> (&str, &str, &str) {
    ("set_index", "set_index_cpu", scenario)
}

fn single_value(
    id: &str,
    values: &[f32],
) -> Result<(crate::StorageBase, crate::FixtureTensor), ValidationError> {
    packed(
        id,
        (&[values.len()], values),
        (true, crate::ViewRecipe::Identity),
    )
}
