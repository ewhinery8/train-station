//! Seed cases for the binary arithmetic families: `add`-like, `div`, `fmod`, `pow` and `pow_scalar`.

use super::{
    PairBody, WIDTH_SCENARIOS, dispatch_case, forward_case, live_layout_cases, negative_stride_gap,
    pair_cases, simd_binary_fixtures, simd_nonzero_binary_fixtures, spec, view_add_like,
    zero_divisor_cases,
};
use crate::contract::{DivValidation, FmodValidation, PowScalarValidation, PowValidation};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::{
    detach_alias_pair, diamond_pair, offset_one, packed, packed_one, packed_pair,
    packed_pair_tracking, transpose_add_pair,
};
use crate::correctness::{CheckKind, FORWARD_VALUES, VJP_VALUES};
use crate::{Fixture, OperationContract, ValidationError, ValidationOperation, ViewRecipe};

pub(in crate::correctness) fn binary_family(
    contract: OperationContract,
    family: &str,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();

    cases.extend(pair_cases(
        contract,
        (family, path, "contiguous"),
        PairBody {
            left: (&[2], &[1.0, -2.0]),
            right: (&[2], &[0.5, 3.0]),
            seed: Some(vec![0.25, -1.5]),
            expected_error: false,
        },
    )?);

    cases.extend(pair_cases(
        contract,
        (family, path, "broadcast"),
        PairBody {
            left: (&[2, 1], &[1.0, -2.0]),
            right: (&[1, 3], &[0.5, 1.5, -1.0]),
            seed: Some(vec![0.5, -1.0, 2.0, 0.25, 1.0, -0.5]),
            expected_error: false,
        },
    )?);

    cases.extend(pair_cases(
        contract,
        (family, path, "invalid_broadcast"),
        PairBody {
            left: (&[2], &[1.0, 2.0]),
            right: (&[3], &[1.0, 2.0, 3.0]),
            seed: None,
            expected_error: true,
        },
    )?);

    cases.extend(view_add_like(contract, (family, path))?);
    cases.push(negative_stride_gap(
        contract,
        (family, path),
        packed_pair((&[2], &[1.0, 2.0]), (&[2], &[0.5, 1.5]))?,
    ));

    cases.push(dispatch_case(
        contract,
        (family, path),
        (
            packed_pair((&[2], &[1.0, -2.0]), (&[2], &[0.5, 3.0]))?,
            Vec::new(),
        ),
    ));

    cases.extend(simd_binary_fixtures(contract, (family, path))?);
    cases.extend(live_layout_cases(contract, (family, path))?);
    cases.extend(special_value_binary(contract, (family, path))?);

    if matches!(
        family,
        "add" | "mul" | "sub" | "div" | "logaddexp" | "maximum" | "minimum"
    ) {
        for (scenario, tracked) in [("left_only", (true, false)), ("right_only", (false, true))] {
            let fixture =
                packed_pair_tracking((&[2], &[1.25, -2.0]), (&[2], &[0.5, 3.0]), tracked)?;
            cases.push(order_case(
                contract,
                (family, path, scenario),
                spec(
                    &fixture,
                    (Vec::new(), 1, Some(vec![0.25, -1.5]), false),
                    (VJP_VALUES, EquivalenceKind::Direct),
                ),
            ));
        }
    }

    if family == "logaddexp" {
        cases.extend(super::logaddexp::cancellation_cases(contract, path)?);
    }

    if family == "add" {
        cases.extend(graph_provenance_add(contract, path)?);
        cases.extend(transposed_add_tiles(contract, path)?);
    }

    Ok(cases)
}

fn transposed_add_tiles(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    use crate::{FixtureTensor, TensorIdentity, TensorLayout};

    let mut cases = Vec::new();

    for (scenario, rows, columns) in [
        ("transpose4_tile", 5usize, 7usize),
        ("transpose8_tile", 8, 8),
        ("transpose8_tail", 9, 17),
        ("transpose8_64", 64, 64),
        ("transpose4_nan", 5, 7),
        ("transpose8_nan", 9, 17),
        ("transpose64_nan", 64, 64),
    ] {
        let specials = scenario.ends_with("nan");
        let left: Vec<_> = (0..rows * columns)
            .map(|index| {
                if specials {
                    f32::from_bits(
                        [
                            0x7fc0_0123,
                            0xff80_0123,
                            0x7f80_0000,
                            0xff80_0000,
                            0x8000_0000,
                        ][index % 5],
                    )
                } else {
                    (index % 19) as f32 * 0.25 - 2.0
                }
            })
            .collect();

        let right: Vec<_> = (0..rows * columns)
            .map(|index| {
                if specials {
                    f32::from_bits(
                        [0x7f80_5678, 0x7fc0_5678, 0xff80_0000, 0x7f80_0000, 0][index % 5],
                    )
                } else {
                    (index % 13) as f32 * -0.5 + 1.0
                }
            })
            .collect();

        let left_base = packed(
            "base-l",
            (&[columns, rows], &left),
            (true, ViewRecipe::Identity),
        )?;
        let right_base = packed(
            "base-r",
            (&[columns, rows], &right),
            (true, ViewRecipe::Identity),
        )?;

        let view = |id: &str, base: &str| {
            FixtureTensor::new(
                id,
                TensorLayout {
                    shape: vec![rows, columns],
                    byte_strides: vec![4, (rows * 4) as isize],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: base.to_string(),
                    leaf_id: Some(format!("leaf-{id}")),
                    view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
                },
            )
        };

        let fixture = Fixture::new(
            vec![left_base.0, right_base.0],
            vec![view("left", "base-l"), view("right", "base-r")],
        );

        for order in [0, 1] {
            if specials && order != 0 {
                continue;
            }

            let checks: &[CheckKind] = if order == 0 {
                FORWARD_VALUES
            } else {
                VJP_VALUES
            };

            cases.push(order_case(
                contract,
                ("add", path, scenario),
                spec(
                    &fixture,
                    (
                        Vec::new(),
                        order,
                        (order == 1).then(|| vec![0.5; rows * columns]),
                        false,
                    ),
                    (checks, EquivalenceKind::Direct),
                ),
            ));
        }
    }

    Ok(cases)
}

fn graph_provenance_add(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let diamond = diamond_pair(&[1.0, -2.0])?;
    let transposed = transpose_add_pair()?;
    let detach = detach_alias_pair()?;
    let mut cases = Vec::new();

    for order in [0u32, 1] {
        let seed = (order == 1).then(|| vec![0.5f32, -1.0]);

        let checks: &[CheckKind] = if order == 0 {
            FORWARD_VALUES
        } else {
            VJP_VALUES
        };

        cases.push(order_case(
            contract,
            ("add", path, "diamond"),
            spec(
                &diamond,
                (Vec::new(), order, seed.clone(), false),
                (checks, EquivalenceKind::Direct),
            ),
        ));
    }

    for order in [0u32, 1] {
        let seed = (order == 1).then(|| vec![1.0f32; 4]);

        let checks: &[CheckKind] = if order == 0 {
            FORWARD_VALUES
        } else {
            VJP_VALUES
        };

        cases.push(order_case(
            contract,
            ("add", path, "transpose_leaf"),
            spec(
                &transposed,
                (Vec::new(), order, seed, false),
                (checks, EquivalenceKind::Direct),
            ),
        ));
    }

    cases.push(forward_case(
        contract,
        ("add", path, "detach_alias"),
        detach,
    ));

    Ok(cases)
}

/// IEEE specials: ±0, NaN, ±Inf, subnormals. Forward only (VJP domains vary).
///
/// Div/fmod keep nonzero divisors so signed-zero and subnormal cases stay
/// in the defined domain (zero divisors remain the dedicated error scenarios).
pub(in crate::correctness) fn special_value_binary(
    contract: OperationContract,
    names: (&str, &str),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (family, path) = names;
    let mut cases = Vec::new();

    let (left_zero, right_zero) = if matches!(family, "div" | "fmod") {
        (
            &[0.0f32, -0.0][..],
            &[1.0f32, -1.0][..], // nonzero divisors; preserve signed-zero numerators
        )
    } else {
        (&[0.0f32, -0.0][..], &[-0.0f32, 0.0][..])
    };

    cases.extend(pair_cases(
        contract,
        (family, path, "signed_zero"),
        PairBody {
            left: (&[2], left_zero),
            right: (&[2], right_zero),
            seed: None,
            expected_error: false,
        },
    )?);

    let (left_nan, right_nan) = if matches!(family, "div" | "fmod") {
        (
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY][..],
            &[1.0f32, 2.0, -3.0][..],
        )
    } else {
        (
            &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY][..],
            &[1.0f32, f32::NAN, 2.0][..],
        )
    };

    cases.extend(pair_cases(
        contract,
        (family, path, "nan_inf"),
        PairBody {
            left: (&[3], left_nan),
            right: (&[3], right_nan),
            seed: None,
            expected_error: false,
        },
    )?);

    let (left_sub, right_sub) = if matches!(family, "div" | "fmod") {
        (&[1.0e-40f32, -1.0e-40][..], &[2.0f32, -2.0][..])
    } else {
        (&[1.0e-40f32, -1.0e-40][..], &[1.0e-40f32, 2.0][..])
    };

    cases.extend(pair_cases(
        contract,
        (family, path, "subnormal"),
        PairBody {
            left: (&[2], left_sub),
            right: (&[2], right_sub),
            seed: None,
            expected_error: false,
        },
    )?);

    Ok(cases)
}

pub(in crate::correctness) fn div_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = DivValidation::contract();
    let path = "div_cpu_scalar";
    let mut cases = binary_family(contract, "div", path)?;
    cases.retain(|case| !case.scenario.starts_with("width_") && case.scenario != "offset");
    cases.extend(simd_nonzero_binary_fixtures(contract, ("div", path))?);
    cases.extend(zero_divisor_cases(contract, "div", path)?);

    cases.extend(pair_cases(
        contract,
        ("div", path, "divisor_magnitude"),
        PairBody {
            left: (&[3], &[1.0e-30, 1.0e30, -1.0e-30]),
            right: (&[3], &[1.0e-30, 1.0e30, -1.0e-30]),
            seed: Some(vec![0.5, -1.0, 2.0]),
            expected_error: false,
        },
    )?);

    Ok(cases)
}

pub(in crate::correctness) fn fmod_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = FmodValidation::contract();
    let path = "fmod_cpu_scalar";
    let mut cases = binary_family(contract, "fmod", path)?;
    cases.retain(|case| !case.scenario.starts_with("width_") && case.scenario != "offset");
    cases.extend(simd_nonzero_binary_fixtures(contract, ("fmod", path))?);
    cases.extend(zero_divisor_cases(contract, "fmod", path)?);

    Ok(cases)
}

pub(in crate::correctness) fn pow_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = PowValidation::contract();
    let path = "pow_cpu_scalar";
    let mut cases = Vec::new();

    cases.extend(pair_cases(
        contract,
        ("pow", path, "zero_base_negative_seed"),
        PairBody {
            left: (&[2], &[0.0, 0.0]),
            right: (&[2], &[2.0, 3.0]),
            seed: Some(vec![-1.0, -0.5]),
            expected_error: false,
        },
    )?);

    cases.extend(pair_cases(
        contract,
        ("pow", path, "contiguous"),
        PairBody {
            left: (&[2], &[1.5, 2.0]),
            right: (&[2], &[0.5, 3.0]),
            seed: Some(vec![0.25, -1.5]),
            expected_error: false,
        },
    )?);

    cases.extend(pair_cases(
        contract,
        ("pow", path, "broadcast"),
        PairBody {
            left: (&[2, 1], &[1.5, 2.0]),
            right: (&[1, 3], &[0.5, 1.5, 2.0]),
            seed: Some(vec![0.5, -1.0, 2.0, 0.25, 1.0, -0.5]),
            expected_error: false,
        },
    )?);

    cases.extend(pair_cases(
        contract,
        ("pow", path, "invalid_broadcast"),
        PairBody {
            left: (&[2], &[1.0, 2.0]),
            right: (&[3], &[1.0, 2.0, 3.0]),
            seed: None,
            expected_error: true,
        },
    )?);

    cases.extend(view_add_like(contract, ("pow", path))?);
    cases.push(negative_stride_gap(
        contract,
        ("pow", path),
        packed_pair((&[2], &[1.5, 2.0]), (&[2], &[0.5, 1.5]))?,
    ));

    cases.push(dispatch_case(
        contract,
        ("pow", path),
        (
            packed_pair((&[2], &[1.5, 2.0]), (&[2], &[0.5, 3.0]))?,
            Vec::new(),
        ),
    ));

    cases.extend(simd_binary_fixtures(contract, ("pow", path))?);
    cases.extend(special_value_binary(contract, ("pow", path))?);

    cases.extend(
        super::pow_mixed::scenarios()
            .into_iter()
            .map(|scenario| scenario.case()),
    );
    cases.extend(super::pow_product::tensor_cases(contract, path)?);
    cases.extend(super::pow_vjp_ranges::tensor_cases(contract, path)?);

    Ok(cases)
}

pub(in crate::correctness) fn pow_scalar_family() -> Result<Vec<SeedCase>, ValidationError> {
    let contract = PowScalarValidation::contract();
    let path = "pow_scalar_cpu_scalar";
    let attrs = 2.0f32.to_le_bytes().to_vec();
    let values = [1.5f32, 2.0, 0.5];
    let fixture = packed_one("input", &[3], &values)?;

    let mut cases = vec![
        order_case(
            contract,
            ("pow_scalar", path, "same_shape"),
            spec(
                &fixture,
                (attrs.clone(), 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Direct),
            ),
        ),
        order_case(
            contract,
            ("pow_scalar", path, "same_shape"),
            spec(
                &fixture,
                (attrs.clone(), 1, Some(vec![0.5, -1.0, 2.0]), false),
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
        dispatch_case(contract, ("pow_scalar", path), (fixture, attrs.clone())),
    ];

    for &(scenario, width) in WIDTH_SCENARIOS {
        let values: Vec<f32> = (0..width).map(|index| index as f32 * 0.25 + 0.5).collect();
        let fixture = packed_one("input", &[width], &values)?;

        // Avoid integer-exponent SIMD specializations (0/1/2/3) so scalar and
        // avx/sse paths stay bitwise comparable under forced ISA configs.
        let width_attrs = 1.5f32.to_le_bytes().to_vec();

        cases.push(order_case(
            contract,
            ("pow_scalar", path, scenario),
            spec(
                &fixture,
                (width_attrs, 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }

    cases.push(order_case(
        contract,
        ("pow_scalar", path, "offset"),
        spec(
            &offset_one(16)?,
            (attrs, 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    ));

    for exponent in (4..=16).flat_map(|value| [value as f32, -(value as f32)]) {
        let mut values = vec![f32::from_bits(0x3f80_0144); 19];
        values[0] = f32::from_bits(0x3f80_029f);
        values[16] = 4294967296.0;
        values[17] = -67108864.0;
        values[18] = 256.0;
        let fixture = packed_one("input", &[19], &values)?;

        cases.push(order_case(
            contract,
            ("pow_scalar", path, &format!("integer_exponent_{exponent}")),
            spec(
                &fixture,
                (exponent.to_le_bytes().to_vec(), 0, None, false),
                (FORWARD_VALUES, EquivalenceKind::Direct),
            ),
        ));
    }

    cases.extend(super::pow_product::scalar_cases(contract, path)?);
    cases.extend(super::pow_vjp_ranges::scalar_cases(contract, path)?);

    Ok(cases)
}
