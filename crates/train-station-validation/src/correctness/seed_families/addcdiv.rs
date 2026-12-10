//! F32 `addcdiv` seeds. The value is the default integer scalar 1.
//!
//! A zero divisor is IEEE: a nonzero numerator is infinite and `0/0` is NaN.

use super::{dispatch_case, spec};
use crate::contract::{AddcdivValidation, ValidationOperation};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::packed;
use crate::correctness::shipping::{ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS};
use crate::{Fixture, ValidationError, ViewRecipe};

const PATH: &str = "addcdiv_cpu_scalar";

/// Contiguous, broadcast, empty, signed-zero, nonfinite, zero-divisor, shape-error and
/// dispatch seeds.
pub(in crate::correctness) fn addcdiv_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = AddcdivValidation::contract();
    let mut cases = Vec::new();

    let contiguous = triple(
        (&[4], &[1.0, -2.0, 0.5, 3.0]),
        (&[4], &[2.0, 0.5, -1.0, 4.0]),
        (&[4], &[0.5, 3.0, 2.0, -0.25]),
    )?;
    push_pair(
        &mut cases,
        (&contiguous, "contiguous", vec![0.25, -1.5, 2.0, 0.5]),
    );

    let broadcast = triple(
        (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        (&[2, 3], &[1.0, -1.0, 0.5, 2.0, -0.5, 1.5]),
        (&[3], &[2.0, -3.0, 0.5]),
    )?;
    push_pair(
        &mut cases,
        (
            &broadcast,
            "broadcast",
            vec![1.0, -0.5, 0.25, 2.0, -1.0, 0.5],
        ),
    );

    let empty = triple((&[0, 3], &[]), (&[0, 3], &[]), (&[3], &[1.0, 2.0, 3.0]))?;
    push_pair(&mut cases, (&empty, "empty", Vec::new()));

    let signed_zero = triple(
        (&[2], &[0.0, -0.0]),
        (&[2], &[-0.0, 1.0]),
        (&[2], &[1.0, -0.0]),
    )?;
    cases.push(forward(&signed_zero, "signed_zero"));

    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let nonfinite = triple(
        (&[3], &[nan, 1.0, inf]),
        (&[3], &[1.0, nan, 2.0]),
        (&[3], &[1.0, 1.0, 0.0]),
    )?;
    cases.push(forward(&nonfinite, "nan_inf"));

    let zero_divisor = triple(
        (&[3], &[1.0, 0.0, -1.0]),
        (&[3], &[1.0, 0.0, 2.0]),
        (&[3], &[0.0, 0.0, 2.0]),
    )?;
    cases.push(forward(&zero_divisor, "zero_divisor"));

    let invalid = triple(
        (&[2], &[1.0, 2.0]),
        (&[3], &[1.0, 2.0, 3.0]),
        (&[1], &[1.0]),
    )?;

    cases.push(order_case(
        contract,
        ("addcdiv", PATH, "invalid_broadcast"),
        spec(
            &invalid,
            (Vec::new(), 0, None, true),
            (ERROR_CHECKS, EquivalenceKind::Direct),
        ),
    ));

    cases.push(dispatch_case(
        contract,
        ("addcdiv", PATH),
        (contiguous, Vec::new()),
    ));

    Ok(cases)
}

fn push_pair(cases: &mut Vec<SeedCase>, body: (&Fixture, &str, Vec<f32>)) {
    let (fixture, scenario, seed) = body;
    cases.push(forward(fixture, scenario));
    let contract = AddcdivValidation::contract();
    cases.push(order_case(
        contract,
        ("addcdiv", PATH, scenario),
        spec(
            fixture,
            (Vec::new(), 1, Some(seed), false),
            (VJP_CHECKS, EquivalenceKind::Direct),
        ),
    ));
}

fn forward(fixture: &Fixture, scenario: &str) -> SeedCase {
    order_case(
        AddcdivValidation::contract(),
        ("addcdiv", PATH, scenario),
        spec(
            fixture,
            (Vec::new(), 0, None, false),
            (FORWARD_CHECKS, EquivalenceKind::Direct),
        ),
    )
}

fn triple(
    left: (&[usize], &[f32]),
    first: (&[usize], &[f32]),
    second: (&[usize], &[f32]),
) -> Result<Fixture, ValidationError> {
    let left = packed("self", left, (true, ViewRecipe::Identity))?;
    let first = packed("t1", first, (true, ViewRecipe::Identity))?;
    let second = packed("t2", second, (true, ViewRecipe::Identity))?;

    Ok(Fixture::new(
        vec![left.0, first.0, second.0],
        vec![left.1, first.1, second.1],
    ))
}
