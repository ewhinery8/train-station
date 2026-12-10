//! IEEE rows outside the mathematical domain: the forward fixtures of a domain value or a zero
//! divisor at the head, the SIMD tail and a later worker partition, and the gradients at the
//! domain boundary.
use super::{forward_case, spec};
use crate::correctness::EquivalenceKind;
use crate::correctness::VJP_VALUES;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed_one, packed_pair};
use crate::{Fixture, OperationContract, ValidationError};

/// Domain-element positions: short, SIMD tail, and past the first worker partition.
const DOMAIN_POSITIONS: [(usize, usize); 2] = [(17, 16), (65_536, 49_157)];

/// IEEE forward fixtures from `build(width, domain_index)`: an element outside the mathematical
/// domain (or a zero divisor) at the first lane group, the SIMD tail and a later worker partition.
/// The values are judged by the F64 oracle and by LibTorch, which returns the same `inf` or NaN
///.
pub(super) fn domain_cases(
    contract: OperationContract,
    names: (&str, &str, &str),
    build: impl Fn(usize, usize) -> Result<Fixture, ValidationError>,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path, scenario) = names;

    [scenario, "invalid_tail", "invalid_late_partition"]
        .into_iter()
        .zip([(2, 1)].into_iter().chain(DOMAIN_POSITIONS))
        .map(|(scenario, (width, at))| {
            Ok(forward_case(
                contract,
                (family, path, scenario),
                build(width, at)?,
            ))
        })
        .collect()
}

/// Inputs at the domain boundary and beyond it, per unary family: the gradient is judged against
/// LibTorch only (the F64 oracle does not score a nonfinite gradient).
fn domain_gradient_inputs(family: &str) -> &'static [f32] {
    match family {
        "log" | "log2" | "log10" | "rsqrt" => &[0.0, -0.0, -1.0, 1.0, f32::MIN_POSITIVE],
        "log1p" => &[-1.0, -1.5, 0.0, 1.0],
        "sqrt" => &[0.0, -0.0, -1.0, 4.0],
        "reciprocal" => &[0.0, -0.0, 2.0, -2.0],
        "asin" | "acos" => &[1.0, -1.0, 2.0, 0.5],
        "acosh" => &[1.0, 0.5, 2.0, 4.0],
        "atanh" => &[1.0, -1.0, 2.0, 0.5],
        _ => &[],
    }
}

/// Gradients at the domain boundary: a finite cotangent (a zero cotangent times an infinite
/// derivative is NaN) and a cotangent of NaN, infinities and a negative zero.
pub(super) fn domain_gradient_cases(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let inputs = domain_gradient_inputs(family);
    let fixture = packed_one("input", &[inputs.len()], inputs)?;
    let finite = [1.0f32, -2.0, 0.0, 0.5, 1.5];
    let nonfinite = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, f32::NAN];

    [
        ("domain_gradient", finite),
        ("domain_gradient_nonfinite_seed", nonfinite),
    ]
    .into_iter()
    .map(|(scenario, seed)| {
        Ok(order_case(
            contract,
            (family, path, scenario),
            spec(
                &fixture,
                (Vec::new(), 1, Some(seed[..inputs.len()].to_vec()), false),
                (VJP_VALUES, EquivalenceKind::Direct),
            ),
        ))
    })
    .collect()
}

/// Zero-divisor fixtures; the zero sits at the SIMD tail and a late partition too. The quotient
/// (or the `fmod`) is the IEEE value LibTorch gives, judged by the F64 oracle and LibTorch
///, and the gradient there is judged by LibTorch.
pub(in crate::correctness) fn zero_divisor_cases(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = domain_cases(contract, (family, path, "zero_divisor"), |width, at| {
        let left: Vec<f32> = (0..width)
            .map(|index| if index % 2 == 0 { 1.0 } else { -2.0 })
            .collect();
        let mut right = vec![1.0f32; width];
        right[at] = 0.0;
        packed_pair((&[width], &left), (&[width], &right))
    })?;

    // Both signs of the dividend and of the zero, a zero dividend and a nonfinite one.
    let left = [1.5f32, -2.0, 0.0, -0.0, f32::INFINITY, f32::NAN, 3.0];
    let right = [0.0f32, 0.0, 0.0, -0.0, 0.0, 0.0, -0.0];
    let fixture = packed_pair((&[7], &left), (&[7], &right))?;

    cases.push(order_case(
        contract,
        (family, path, "zero_divisor_gradient"),
        spec(
            &fixture,
            (
                Vec::new(),
                1,
                Some(vec![1.0, -0.5, 2.0, 1.0, 0.0, 1.0, f32::NAN]),
                false,
            ),
            (VJP_VALUES, EquivalenceKind::Direct),
        ),
    ));

    Ok(cases)
}
