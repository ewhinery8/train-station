//! Typed copies preserve the F32 population and all its public geometry and demand cases.
use train_station::{Bf16, F16};

use crate::correctness::{LedgerRow, ObligationKind, ReferenceNote, SeedCase};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout};

pub(super) fn width(dtype: &str) -> usize {
    if dtype == "f64" { 8 } else { 2 }
}

pub(super) fn encode(dtype: &str, values: &[f64]) -> Vec<u8> {
    match dtype {
        "f64" => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        "f16" => values
            .iter()
            .flat_map(|&value| F16::from_f64(value).to_bits().to_le_bytes())
            .collect(),
        _ => values
            .iter()
            .flat_map(|&value| Bf16::from_f64(value).to_bits().to_le_bytes())
            .collect(),
    }
}

pub(super) fn decode(dtype: &str, bytes: &[u8]) -> Vec<f64> {
    if dtype == "f64" {
        return bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| f64::from_le_bytes(*word))
            .collect();
    }

    let (fraction_bits, bias): (i32, i32) = if dtype == "bf16" { (7, 127) } else { (10, 15) };
    let exponent_mask = (1 << (15 - fraction_bits)) - 1;

    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| {
            let bits = u16::from_le_bytes(*word);
            let exponent = (bits >> fraction_bits) & exponent_mask;
            let fraction = bits & ((1 << fraction_bits) - 1);

            let magnitude = if exponent == exponent_mask {
                if fraction == 0 {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            } else if exponent == 0 {
                f64::from(fraction) * 2f64.powi(1 - bias - fraction_bits)
            } else {
                (1.0 + f64::from(fraction) / 2f64.powi(fraction_bits))
                    * 2f64.powi(i32::from(exponent) - bias)
            };

            if bits & 0x8000 != 0 {
                -magnitude
            } else {
                magnitude
            }
        })
        .collect()
}

fn fixture(case: &SeedCase, dtype: &str) -> Fixture {
    let bytes = width(dtype);

    let bases = case
        .fixture
        .bases()
        .iter()
        .map(|base| {
            let values: Vec<_> = base
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| {
                    let value = f32::from_le_bytes(*word);
                    if case.scenario == "point_special" && value.is_subnormal() {
                        let minimum = match dtype {
                            "f64" => f64::from_bits(1),
                            "f16" => 2f64.powi(-24),
                            _ => 2f64.powi(-133),
                        };
                        minimum.copysign(f64::from(value))
                    } else {
                        f64::from(value)
                    }
                })
                .collect();

            StorageBase::typed(
                base.id(),
                dtype,
                (base.shape().to_vec(), encode(dtype, &values)),
            )
        })
        .collect();

    let tensors = case
        .fixture
        .tensors()
        .iter()
        .map(|tensor| {
            FixtureTensor::new(
                tensor.name(),
                TensorLayout {
                    shape: tensor.shape().to_vec(),
                    byte_strides: tensor
                        .byte_strides()
                        .iter()
                        .map(|&stride| stride / 4 * bytes as isize)
                        .collect(),
                    byte_offset: tensor.byte_offset() / 4 * bytes,
                },
                TensorIdentity {
                    base_id: tensor.base_id().into(),
                    leaf_id: tensor.leaf_id().map(str::to_string),
                    view_recipe: tensor.view_recipe().clone(),
                },
            )
        })
        .collect();

    Fixture::new(bases, tensors)
}

pub(in crate::correctness) fn cases(source: &[SeedCase]) -> Vec<SeedCase> {
    let mut result = Vec::new();
    for dtype in ["f64", "f16", "bf16"] {
        for original in source {
            let mut case = original.clone();
            case.fixture = fixture(original, dtype);
            case.scenario = format!("{dtype}_{}", original.scenario);
            case.case_id = format!("{dtype}-{}", original.case_id);

            // The dedicated typed executor transports F64 seeds as F64 and
            // half seeds as F32, then the worker casts once at the seed boundary.
            if dtype == "f64" {
                case.seed_wide = case
                    .seed
                    .as_ref()
                    .map(|seed| seed.iter().copied().map(f64::from).collect());
            }

            case.checks = crate::correctness::conv::checks(&case).to_vec();
            let note = if case.equivalence == "normalized" {
                ReferenceNote::NormalizedOracle
            } else {
                ReferenceNote::Available
            };

            let row = LedgerRow::new_typed(
                (
                    &case.family,
                    case.derivative_order,
                    &case.path,
                    &case.scenario,
                    dtype,
                ),
                ObligationKind::SupportedDomain,
                (note, crate::correctness::conv::checks(&case)),
            );
            case.obligation_ids = vec![row.id().into()];
            result.push(case);
        }
    }
    result
}

pub(in crate::correctness) fn dtype(case: &SeedCase) -> &'static str {
    match case.fixture.bases()[0].dtype() {
        "f64" => "f64",
        "f16" => "f16",
        "bf16" => "bf16",
        "c64" => "c64",
        "c128" => "c128",
        _ => "f32",
    }
}

pub(in crate::correctness) fn checks(case: &SeedCase) -> &'static [crate::correctness::CheckKind] {
    match (
        case.expected_error,
        case.derivative_order,
        case.scenario.as_str(),
    ) {
        (true, _, _) => crate::correctness::shipping::ERROR_CHECKS,
        (_, 0, _) => crate::correctness::shipping::FORWARD_CHECKS,
        (_, _, "grouped_bias") => crate::correctness::shipping::VJP_FD_CHECKS,
        _ => crate::correctness::shipping::VJP_CHECKS,
    }
}
