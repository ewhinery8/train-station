//! F32 `lerp` seeds. The weight is the boundary scalar `0.5`.

use super::{dispatch_case, spec};
use crate::contract::{LerpValidation, ValidationOperation};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::packed;
use crate::correctness::shipping::{ERROR_CHECKS, FORWARD_CHECKS, VJP_CHECKS};
use crate::{Fixture, ValidationError, ViewRecipe};

const PATH: &str = "lerp_cpu_scalar";

/// Contiguous, broadcast, empty, signed-zero, nonfinite, shape-error and dispatch seeds.
pub(in crate::correctness) fn lerp_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = LerpValidation::contract();
    let mut cases = Vec::new();

    let contiguous = pair(
        (&[4], &[1.0, -2.0, 0.5, 3.0]),
        (&[4], &[2.0, 0.5, -1.0, 4.0]),
    )?;
    push_pair(
        &mut cases,
        (&contiguous, "contiguous", vec![0.25, -1.5, 2.0, 0.5]),
    );

    let broadcast = pair(
        (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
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

    let empty = pair((&[0, 3], &[]), (&[3], &[1.0, 2.0, 3.0]))?;
    push_pair(&mut cases, (&empty, "empty", Vec::new()));
    let signed_zero = pair((&[2], &[0.0, -0.0]), (&[2], &[-0.0, 1.0]))?;
    cases.push(forward(&signed_zero, "signed_zero"));
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let nonfinite = pair((&[3], &[nan, 1.0, inf]), (&[3], &[1.0, nan, 2.0]))?;
    cases.push(forward(&nonfinite, "nan_inf"));
    let invalid = pair((&[2], &[1.0, 2.0]), (&[3], &[1.0, 2.0, 3.0]))?;
    cases.push(order_case(
        contract,
        ("lerp", PATH, "invalid_broadcast"),
        spec(
            &invalid,
            (Vec::new(), 0, None, true),
            (ERROR_CHECKS, EquivalenceKind::Direct),
        ),
    ));
    cases.push(dispatch_case(
        contract,
        ("lerp", PATH),
        (contiguous, Vec::new()),
    ));

    Ok(cases)
}

fn push_pair(cases: &mut Vec<SeedCase>, body: (&Fixture, &str, Vec<f32>)) {
    let (fixture, scenario, seed) = body;
    cases.push(forward(fixture, scenario));
    let contract = LerpValidation::contract();
    cases.push(order_case(
        contract,
        ("lerp", PATH, scenario),
        spec(
            fixture,
            (Vec::new(), 1, Some(seed), false),
            (VJP_CHECKS, EquivalenceKind::Direct),
        ),
    ));
}

fn forward(fixture: &Fixture, scenario: &str) -> SeedCase {
    order_case(
        LerpValidation::contract(),
        ("lerp", PATH, scenario),
        spec(
            fixture,
            (Vec::new(), 0, None, false),
            (FORWARD_CHECKS, EquivalenceKind::Direct),
        ),
    )
}

fn pair(start: (&[usize], &[f32]), end: (&[usize], &[f32])) -> Result<Fixture, ValidationError> {
    let start = packed("start", start, (true, ViewRecipe::Identity))?;
    let end = packed("end", end, (true, ViewRecipe::Identity))?;
    Ok(Fixture::new(vec![start.0, end.0], vec![start.1, end.1]))
}
