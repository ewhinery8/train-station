//! SIMD-width, offset and live-layout fixtures for the unary and binary seed families.

use super::PairBody;
use super::mutation::{forward_case, pair_cases};
use crate::correctness::cases::SeedCase;
use crate::correctness::seed_graphs::{offset_one, offset_pair, packed_one, packed_pair};
use crate::{Fixture, OperationContract, ValidationError};

pub(in crate::correctness) fn simd_binary_fixtures(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let mut cases = Vec::new();
    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<f32> = (0..width).map(|index| index as f32 * 0.25).collect();
        let fixture = packed_pair((&[width], &values), (&[width], &values))?;
        cases.push(forward_case(contract, (family, path, scenario), fixture));
    }

    cases.push(forward_case(
        contract,
        (family, path, "offset"),
        offset_pair(16)?,
    ));

    Ok(cases)
}

pub(in crate::correctness) fn simd_nonzero_binary_fixtures(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let mut cases = Vec::new();
    for &(scenario, width) in WIDTH_SCENARIOS {
        let left: Vec<f32> = (0..width).map(|index| index as f32 * 0.25).collect();

        let right: Vec<f32> = (0..width)
            .map(|index| (index as f32 + 1.0) * 0.25)
            .collect();
        let fixture = packed_pair((&[width], &left), (&[width], &right))?;
        cases.push(forward_case(contract, (family, path, scenario), fixture));
    }

    cases.push(forward_case(
        contract,
        (family, path, "offset"),
        offset_pair(16)?,
    ));

    Ok(cases)
}

pub(in crate::correctness) fn live_layout_cases(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let mut cases = Vec::new();
    for (scenario, width) in [("splat_w7", 7usize), ("splat_w8", 8), ("splat_w9", 9)] {
        let left: Vec<f32> = (0..width).map(|index| index as f32 + 1.0).collect();
        let seed: Vec<f32> = (0..width)
            .map(|index| (index as f32 + 1.0) * 0.25)
            .collect();
        cases.extend(pair_cases(
            contract,
            (family, path, scenario),
            PairBody {
                left: (&[width], &left),
                right: (&[1], &[3.0]),
                seed: Some(seed),
                expected_error: false,
            },
        )?);
    }

    for (scenario, width) in [
        ("row_w7", 7usize),
        ("row_w8", 8),
        ("row_w9", 9),
        ("row_w17", 17),
    ] {
        let rows = 3usize;
        let left: Vec<f32> = (0..rows * width).map(|index| index as f32 + 1.0).collect();
        let right: Vec<f32> = (0..width).map(|index| (index as f32 + 1.0) * 0.5).collect();
        let seed: Vec<f32> = (0..rows * width)
            .map(|index| (index as f32 + 1.0) * 0.125)
            .collect();
        cases.extend(pair_cases(
            contract,
            (family, path, scenario),
            PairBody {
                left: (&[rows, width], &left),
                right: (&[width], &right),
                seed: Some(seed),
                expected_error: false,
            },
        )?);
    }

    let left = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let right = [0.5f32, 1.5, 2.5];
    let seed: Vec<f32> = (0..24).map(|index| (index as f32 + 1.0) * 0.25).collect();
    cases.extend(pair_cases(
        contract,
        (family, path, "multi_axis"),
        PairBody {
            left: (&[2, 1, 4], &left),
            right: (&[1, 3, 1], &right),
            seed: Some(seed),
            expected_error: false,
        },
    )?);
    cases.extend(pair_cases(
        contract,
        (family, path, "empty_row"),
        PairBody {
            left: (&[0, 4], &[]),
            right: (&[4], &[1.0, 2.0, 3.0, 4.0]),
            seed: None,
            expected_error: false,
        },
    )?);

    Ok(cases)
}

pub(in crate::correctness) fn simd_unary_fixtures(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let mut cases = Vec::new();
    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<f32> = (0..width)
            .map(|index| math_simd_value(family, index, width))
            .collect();
        let fixture = packed_one("input", &[width], &values)?;
        cases.push(forward_case(contract, (family, path, scenario), fixture));
    }

    cases.push(forward_case(
        contract,
        (family, path, "offset"),
        offset_one_math(family, 16)?,
    ));

    Ok(cases)
}

fn math_simd_value(family: &str, index: usize, _width: usize) -> f32 {
    match family {
        "log" | "log2" | "log10" | "rsqrt" => (index % 1024) as f32 * 0.25 + 0.5,
        "log1p" => (index % 64) as f32 * 0.025 - 0.5, // (-0.5, ~1.075) ⊂ (−1, ∞)
        "sqrt" => (index % 1024) as f32 * 0.25,
        "reciprocal" => {
            let value = (index % 1024) as f32 * 0.25 - 1.0;
            if value == 0.0 { 0.25 } else { value }
        }
        // Overflow, underflow, subnormal threshold, then the finite window.
        "exp" | "exp2" | "expm1" => match index % 8 {
            0 => 89.0,
            1 => 128.0,
            2 => -150.0,
            3 => -104.0,
            4 => f32::from_bits(1),
            5 => f32::MIN_POSITIVE,
            6 => f32::from_bits(0x007f_ffff),
            _ => (index % 41) as f32 * 0.5 - 10.0,
        },
        "asin" | "acos" | "atanh" => (index % 16) as f32 * 0.05 - 0.4,
        "acosh" => (index % 16) as f32 * 0.25 + 1.0,
        _ => index as f32 * 0.25 - 1.0,
    }
}

fn offset_one_math(family: &str, width: usize) -> Result<Fixture, ValidationError> {
    // Reuse packed offset fixture but keep values in-domain for fallible families.
    if matches!(
        family,
        "log"
            | "log2"
            | "log10"
            | "log1p"
            | "sqrt"
            | "rsqrt"
            | "reciprocal"
            | "asin"
            | "acos"
            | "acosh"
            | "atanh"
    ) {
        let values: Vec<f32> = (0..width)
            .map(|index| math_simd_value(family, index, width))
            .collect();
        packed_one("input", &[width], &values)
    } else {
        offset_one(width)
    }
}

pub(in crate::correctness) const WIDTH_SCENARIOS: &[(&str, usize)] = &[
    ("width_0", 0),
    ("width_1", 1),
    ("width_3", 3),
    ("width_4", 4),
    ("width_5", 5),
    ("width_7", 7),
    ("width_8", 8),
    ("width_9", 9),
    ("width_15", 15),
    ("width_16", 16),
    ("width_17", 17),
    // 65536 F32: unary issued ≈ 256 KiB, binary ≈ 768 KiB — admits team4.
    // Named width_* so div/fmod retain strips the generic binary copy before
    // re-adding the nonzero-width suite once.
    ("width_invariance_team", 65536),
];
