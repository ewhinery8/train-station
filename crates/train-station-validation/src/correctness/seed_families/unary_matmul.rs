//! Seed cases for `gelu`, the math unary families and `matmul`.

use super::{
    PairBody, dispatch_case, forward_case, inner_slice_unary, pair_cases, simd_unary_fixtures, spec,
};
use crate::contract::MatmulValidation;
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{packed_one, packed_pair, packed_pair_tracking};
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::{OperationContract, ValidationError, ValidationOperation};

mod shapes;

/// Erf (attribute 0) and tanh (attribute 1), including a large finite seed at 0 and the
/// negative-tail edge fixture.
pub(in crate::correctness) fn gelu_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = crate::contract::GeluValidation::contract();
    let mut erf = unary_family(contract, "gelu", "gelu_cpu_scalar")?;
    erf.push(gelu_large_seed(contract)?);
    erf.push(gelu_edge_forward(contract)?);

    for case in &mut erf {
        case.attributes = vec![0];
    }
    let tanh: Vec<SeedCase> = erf.iter().cloned().map(tanh_variant).collect();
    erf.extend(tanh);

    Ok(erf)
}

/// The Tanh twin of an Erf GELU case: attribute `1`, `-tanh` case id, `/tanh` obligation ids.
pub(in crate::correctness) fn tanh_variant(mut case: SeedCase) -> SeedCase {
    case.attributes = vec![1];
    case.case_id = format!("{}-tanh", case.case_id);
    case.obligation_ids = case
        .obligation_ids
        .iter()
        .map(|id| format!("{id}/tanh"))
        .collect();
    case
}

/// Negative-tail inputs for GELU: the review's `-6..-10`, the wrong-zero thresholds
/// (Tanh near `-7.2`, Erf near `-8.375`), the first points past each 1 / 2 ULP limit of the
/// cancelled form, and the f32 underflow edge of both attributes.
const GELU_TAIL: [f32; 24] = [
    -5.695_327,
    -5.8125,
    -5.94,
    -6.0,
    -6.195_314,
    -6.44,
    -6.914_064,
    -7.0,
    -7.2,
    -7.200_041,
    -7.25,
    -8.0,
    -8.374_39,
    -8.375,
    -9.0,
    -10.0,
    -10.770_868,
    -11.0,
    -12.0,
    -13.0,
    -14.0,
    -14.356_068,
    -0.751_791_5,
    -0.752_461_4,
];

fn gelu_edge_forward(contract: OperationContract) -> Result<SeedCase, ValidationError> {
    // Separate from `special_values`: one rounding-midpoint input makes that whole
    // fixture inconclusive, which would hide the negative tail and `1e20`.
    let mut values = vec![-6.0f32, -5.0, -4.0, 4.0, 1.0e20, -1.0e20];
    values.extend(GELU_TAIL);
    let fixture = packed_one("input", &[values.len()], &values)?;
    Ok(order_case(
        contract,
        ("gelu", "gelu_cpu_scalar", "rounded_edges"),
        spec(
            &fixture,
            (vec![0], 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    ))
}

/// Seeded gradient edges: the cancelled form is wrong from `-5.8` (Tanh) and `-6.9` (Erf); a
/// large finite seed on the zero crossing and on the tail.
fn gelu_large_seed(contract: OperationContract) -> Result<SeedCase, ValidationError> {
    let fixture = packed_one("input", &[2], &[0.0, -0.0])?;
    Ok(order_case(
        contract,
        ("gelu", "gelu_cpu_scalar", "large_finite_seed"),
        spec(
            &fixture,
            (vec![0], 1, Some(vec![1.0e20, -1.0e20]), false),
            (VJP_VALUES, EquivalenceKind::Direct),
        ),
    ))
}

pub(in crate::correctness) fn unary_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let values = math_unary_values(family);
    let scenario = if family == "sum" {
        "full_reduce"
    } else {
        "same_shape"
    };
    let seed = if family == "sum" {
        vec![1.25]
    } else {
        vec![0.5, -1.0, 2.0]
    };
    let fixture = packed_one("input", &[3], &values)?;
    let mut cases = vec![
        order_case(
            contract,
            (family, path, scenario),
            spec(
                &fixture,
                (Vec::new(), 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Direct),
            ),
        ),
        order_case(
            contract,
            (family, path, scenario),
            spec(
                &fixture,
                (Vec::new(), 1, Some(seed), false),
                (
                    &[
                        CheckKind::Vjp,
                        CheckKind::GradientState,
                        CheckKind::FiniteDifference,
                    ],
                    EquivalenceKind::Direct,
                ),
            ),
        ),
        dispatch_case(contract, (family, path), (fixture, Vec::new())),
    ];

    cases.extend(simd_unary_fixtures(contract, (family, path))?);
    cases.extend(inner_slice_unary(contract, (family, path))?);
    cases.extend(special_value_unary(contract, (family, path))?);

    if family == "sum" {
        cases.extend(shapes::sum()?);
    }

    if let Some((scenario, valid, invalid)) = math_domain(family) {
        cases.extend(super::domain::domain_cases(
            contract,
            (family, path, scenario),
            |width, at| {
                let mut values = vec![valid; width];
                values[at] = invalid;
                packed_one("input", &[width], &values)
            },
        )?);
        cases.extend(super::domain::domain_gradient_cases(
            contract,
            (family, path),
        )?);
    }

    Ok(cases)
}

fn math_unary_values(family: &str) -> [f32; 3] {
    match family {
        // Stay in the open domain. Finite differences step off the point, so a
        // closed endpoint (acosh(1)) aborts the graded case even though the
        // forward accepts it. The endpoint stays on the special-value forward.
        "log" | "log2" | "log10" | "rsqrt" => [1.0, 2.0, 0.5],
        "log1p" => [0.0, 0.5, -0.25],
        "sqrt" => [0.25, 1.0, 4.0],
        "reciprocal" => [1.0, -2.0, 0.5],
        "asin" | "acos" | "atanh" => [0.0, 0.5, -0.5],
        "acosh" => [1.5, 2.0, 4.0],
        _ => [1.0, -2.0, 0.5],
    }
}

/// Unary domain: `(scenario, valid fill, element outside the mathematical domain)`. The result
/// there is the IEEE one: `-inf`, `+inf` or NaN.
fn math_domain(family: &str) -> Option<(&'static str, f32, f32)> {
    match family {
        "log" | "log2" | "log10" | "rsqrt" => Some(("nonpositive", 1.0, 0.0)),
        "log1p" => Some(("at_or_below_minus_one", 0.0, -1.0)),
        "sqrt" => Some(("negative", 1.0, -1.0)),
        "reciprocal" => Some(("zero", 1.0, 0.0)),
        "asin" | "acos" => Some(("outside_unit", 0.0, 2.0)),
        "acosh" => Some(("below_one", 2.0, 0.5)),
        "atanh" => Some(("unit_pole", 0.0, 1.0)),
        _ => None,
    }
}

/// Inputs outside the mathematical domain of a unary family (`log(0)`, `sqrt(-1)`, ...); NaN
/// stays in-domain. The result is the IEEE one, scored like every other input. The exhaustive
/// oracle counts these inputs.
pub(in crate::correctness) fn outside_domain(family: &str, x: f32) -> bool {
    match family {
        "log" | "log2" | "log10" | "rsqrt" => x <= 0.0,
        "log1p" => x <= -1.0,
        "sqrt" => x < 0.0,
        "reciprocal" => x == 0.0,
        "asin" | "acos" => x.abs() > 1.0,
        "acosh" => x < 1.0,
        "atanh" => x.abs() >= 1.0,
        _ => false,
    }
}

const SPECIAL_VALUES: [f32; 13] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    f32::from_bits(1),
    -f32::from_bits(1),
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    f32::MAX,
    -f32::MAX,
    1.0,
    -1.0,
];

const ABOVE_ONE: f32 = f32::from_bits(0x3f80_0001);
const BELOW_ONE: f32 = f32::from_bits(0x3f7f_ffff);
const ABOVE_MINUS_ONE: f32 = f32::from_bits(0xbf7f_ffff);

/// Family thresholds: overflow/underflow edges and the neighbors of domain endpoints.
fn special_extras(family: &str) -> &'static [f32] {
    match family {
        "exp" => &[
            88.72283, 88.72284, -87.33655, -103.97208, -103.97209, 128.0, -150.0,
        ],
        "exp2" => &[127.99999, 128.0, -126.0, -149.0, -150.0],
        "expm1" => &[88.72283, 88.72284, 1e-8, -1e-8, -17.0, -88.0],
        "log" | "log2" | "log10" => &[ABOVE_ONE, BELOW_ONE, 10.0, 2.0],
        "log1p" => &[ABOVE_MINUS_ONE, 1e-8, -1e-8],
        "sqrt" | "rsqrt" => &[4.0, 0.25, 2.0],
        "reciprocal" => &[3.0, -3.0],
        "sin" | "cos" | "sinh" | "cosh" | "tanh" | "asinh" | "atan" | "erf" | "erfc" => {
            &[0.5, -0.5, 2.0, -2.0]
        }
        "tan" => &[0.5, -0.5, 1.0, -1.0],
        "gelu" => &[
            -6.0, -5.0, -4.0, 4.0, 1.0e20, -1.0e20, -7.0, -8.0, -9.0, -10.0,
        ],
        "asin" | "acos" | "atanh" => &[0.0, 0.5, -0.5, 0.9],
        "acosh" => &[1.0, 1.5, 2.0, 8.0],
        _ => &[],
    }
}

/// Finite-gradient special inputs per family; overflowing slopes are excluded.
fn special_vjp_values(family: &str) -> &'static [f32] {
    const INF: f32 = f32::INFINITY;
    const MAX: f32 = f32::MAX;
    match family {
        "abs" | "neg" | "sign" => &[f32::NAN, 0.0, -0.0, INF, -INF, MAX, 1e-45],
        "exp" | "exp2" | "expm1" => &[-INF, -MAX, -150.0, 1e-45, 0.0, -0.0],
        "log" | "log2" | "log10" => &[INF, MAX, 1.0, ABOVE_ONE, f32::MIN_POSITIVE],
        "log1p" => &[INF, MAX, 0.0, -0.0, 1e-8, -0.5],
        "sqrt" => &[INF, MAX, 1.0, 4.0, f32::MIN_POSITIVE],
        "rsqrt" => &[INF, MAX, 1.0, 4.0],
        "reciprocal" => &[INF, -INF, MAX, 1.0, -2.0],
        "sin" | "cos" | "sinh" | "cosh" | "asinh" | "atan" | "erf" | "erfc" => {
            &[0.0, -0.0, 0.5, -1.0]
        }
        "tan" | "tanh" => &[0.0, -0.0, 0.5, -0.5],
        "relu" | "leaky_relu" | "sigmoid" | "silu" | "clamp" => &[0.0, -0.0, 0.5, -0.5, 1.0, -1.0],
        // Negative tail under seed 1. `1e20` is forward-only: LibTorch's tanh
        // VJP is NaN there, and the F32 gate rejects that pair.
        "gelu" => &[
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            -4.0,
            -5.0,
            -5.8125,
            -6.0,
            -6.914_064,
            -7.0,
            -7.200_041,
            -7.25,
            -8.0,
            -8.374_39,
            -9.0,
            -10.0,
            -0.751_791_5,
            -0.752_461_4,
            4.0,
        ],
        "asin" | "acos" | "atanh" => &[0.0, 0.5, -0.5, 0.9],
        "acosh" => &[1.5, 2.0, 4.0],
        _ => &[],
    }
}

/// IEEE specials and domain edges for forward, plus finite-gradient specials for VJP.
fn special_value_unary(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;

    if family == "sum" || family == "softmax" {
        return Ok(Vec::new());
    }

    let values: Vec<f32> = SPECIAL_VALUES
        .iter()
        .chain(special_extras(family))
        .copied()
        .collect();
    let fixture = packed_one("input", &[values.len()], &values)?;
    let mut cases = vec![forward_case(
        contract,
        (family, path, "special_values"),
        fixture,
    )];

    let vjp_values = special_vjp_values(family);
    if !vjp_values.is_empty() {
        let fixture = packed_one("input", &[vjp_values.len()], vjp_values)?;
        cases.push(order_case(
            contract,
            (family, path, "special_values"),
            spec(
                &fixture,
                (Vec::new(), 1, Some(vec![1.0; vjp_values.len()]), false),
                (VJP_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }

    Ok(cases)
}

pub(in crate::correctness) fn matmul_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = MatmulValidation::contract();
    let path = "matmul_cpu_scalar";
    let mut cases = Vec::new();

    for (scenario, tracked) in [("left_only", (true, false)), ("right_only", (false, true))] {
        let fixture = packed_pair_tracking(
            (&[2, 3], &[1.0, 0.5, -1.0, 2.0, -0.5, 1.5]),
            (&[3, 2], &[1.0, -1.0, 0.5, 2.0, -2.0, 0.25]),
            tracked,
        )?;
        cases.push(order_case(
            contract,
            ("matmul", path, scenario),
            spec(
                &fixture,
                (Vec::new(), 1, Some(vec![0.5, -1.25, 1.0, 0.25]), false),
                (VJP_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }

    cases.extend(pair_cases(
        contract,
        ("matmul", path, "dot"),
        PairBody {
            left: (&[3], &[1.0, -2.0, 0.5]),
            right: (&[3], &[0.5, 1.0, -1.0]),
            seed: Some(vec![1.0]),
            expected_error: false,
        },
    )?);
    cases.extend(pair_cases(
        contract,
        ("matmul", path, "matvec"),
        PairBody {
            left: (&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            right: (&[3], &[0.5, -1.0, 2.0]),
            seed: Some(vec![0.25, -0.5]),
            expected_error: false,
        },
    )?);
    cases.extend(pair_cases(
        contract,
        ("matmul", path, "gemm"),
        PairBody {
            left: (&[2, 3], &[1.0, 0.5, -1.0, 2.0, -0.5, 1.5]),
            right: (&[3, 2], &[1.0, -1.0, 0.5, 2.0, -2.0, 0.25]),
            seed: Some(vec![0.5, -1.25, 1.0, 0.25]),
            expected_error: false,
        },
    )?);
    cases.extend(pair_cases(
        contract,
        ("matmul", path, "batched_broadcast"),
        PairBody {
            left: (&[2, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0, 0.5, 1.5, -1.0, 2.0]),
            right: (&[1, 2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 0.5, 0.0, 0.0, 0.5]),
            seed: None,
            expected_error: false,
        },
    )?);
    cases.extend(pair_cases(
        contract,
        ("matmul", path, "empty_contract"),
        PairBody {
            left: (&[2, 0], &[]),
            right: (&[0, 3], &[]),
            seed: None,
            expected_error: false,
        },
    )?);
    cases.extend(pair_cases(
        contract,
        ("matmul", path, "invalid_rank0"),
        PairBody {
            left: (&[], &[1.0]),
            right: (&[2], &[1.0, 2.0]),
            seed: None,
            expected_error: true,
        },
    )?);

    cases.push(dispatch_case(
        contract,
        ("matmul", path),
        (
            packed_pair(
                (&[2, 3], &[1.0, 0.5, -1.0, 2.0, -0.5, 1.5]),
                (&[3, 2], &[1.0, -1.0, 0.5, 2.0, -2.0, 0.25]),
            )?,
            Vec::new(),
        ),
    ));

    let left: Vec<f32> = (0..85).map(|index| index as f32 * 0.1).collect();
    let right: Vec<f32> = (0..153).map(|index| index as f32 * 0.05).collect();
    let rect = packed_pair((&[5, 17], &left), (&[17, 9], &right))?;
    cases.push(order_case(
        contract,
        ("matmul", path, "rect_tile"),
        spec(
            &rect,
            (Vec::new(), 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    ));

    let wide_left: Vec<f32> = (0..32).map(|index| index as f32 * 0.25).collect();
    let wide_right: Vec<f32> = (0..128).map(|index| index as f32 * 0.125).collect();
    let wide = packed_pair((&[4, 8], &wide_left), (&[8, 16], &wide_right))?;
    cases.push(order_case(
        contract,
        ("matmul", path, "n16_tile"),
        spec(
            &wide,
            (Vec::new(), 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    ));
    cases.extend(shapes::matmul()?);

    Ok(cases)
}
