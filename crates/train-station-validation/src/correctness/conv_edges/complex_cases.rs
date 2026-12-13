//! Complex convolution and RMS populations, with native-width nonuniform cotangents.
use crate::contract::{NormalizationWords, RmsNormValidation};
use crate::correctness::cases::{OrderSpec, order_case};
use crate::correctness::{EquivalenceKind, LedgerRow, ObligationKind, ReferenceNote, SeedCase};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

pub(super) fn width(dtype: &str) -> usize {
    if dtype == "c64" { 8 } else { 16 }
}

pub(super) fn encode(dtype: &str, values: &[f64]) -> Vec<u8> {
    if dtype == "c64" {
        values
            .iter()
            .flat_map(|&value| (value as f32).to_le_bytes())
            .collect()
    } else {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}

pub(super) fn decode(dtype: &str, bytes: &[u8]) -> Vec<f64> {
    if dtype == "c64" {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f64::from(f32::from_le_bytes(*word)))
            .collect()
    } else {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| f64::from_le_bytes(*word))
            .collect()
    }
}

fn checks(case: &SeedCase) -> &'static [crate::correctness::CheckKind] {
    if case.expected_error {
        crate::correctness::shipping::ERROR_CHECKS
    } else if case.derivative_order == 0 {
        crate::correctness::shipping::FORWARD_CHECKS
    } else {
        crate::correctness::shipping::VJP_CHECKS
    }
}

fn identify(case: &mut SeedCase) {
    let row = LedgerRow::new_typed(
        (
            &case.family,
            case.derivative_order,
            &case.path,
            &case.scenario,
            crate::correctness::conv::dtype(case),
        ),
        ObligationKind::SupportedDomain,
        (
            if case.equivalence == "normalized" {
                ReferenceNote::NormalizedOracle
            } else {
                ReferenceNote::Available
            },
            checks(case),
        ),
    );

    case.obligation_ids = vec![row.id().into()];
}

pub(in crate::correctness) fn convolution(source: &[SeedCase]) -> Vec<SeedCase> {
    let mut result = Vec::new();
    for dtype in ["c64", "c128"] {
        for original in source.iter().filter(|case| {
            [
                "grouped_bias",
                "input_only",
                "weight_only",
                "bias_only",
                "channels_last",
                "reversed",
                "offset",
                "strided_weight",
                "stride",
                "dilation",
                "same_even",
                "valid",
                "depthwise",
                "pointwise",
                "unbatched",
                "empty_batch",
                "zero_channels",
                "single_position",
                "padded_inf_weight",
                "point_special",
                "zero_stride",
                "zero_dilation",
                "zero_groups",
                "bad_groups",
                "same_stride",
            ]
            .contains(&case.scenario.as_str())
        }) {
            if original.scenario == "padded_inf_weight" && original.derivative_order != 0 {
                continue;
            }

            let mut case = original.clone();
            case.fixture = convolution_fixture(original, dtype);
            case.path = format!("{}_complex_cpu_scalar", case.family);
            case.scenario = format!(
                "complex_{dtype}_{}",
                if original.scenario == "point_special" {
                    "ieee_nan"
                } else {
                    &original.scenario
                }
            );
            case.case_id = format!("{dtype}-{}", original.case_id);
            case.seed_wide = original.seed.as_ref().map(|seed| {
                seed.iter()
                    .enumerate()
                    .flat_map(|(index, &value)| {
                        [f64::from(value), ((index * 5 % 13) as f64 - 6.0) / 16.0]
                    })
                    .collect()
            });
            case.checks = if case.expected_error {
                crate::correctness::shipping::ERROR_CHECKS
            } else if case.derivative_order == 0 {
                crate::correctness::shipping::FORWARD_CHECKS
            } else {
                crate::correctness::shipping::VJP_CHECKS
            }
            .to_vec();

            identify(&mut case);
            result.push(case);
        }
    }
    result
}

fn convolution_fixture(case: &SeedCase, dtype: &str) -> Fixture {
    let bytes = width(dtype);

    let bases = case
        .fixture
        .bases()
        .iter()
        .enumerate()
        .map(|(ordinal, base)| {
            let values: Vec<_> = base
                .bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|word| {
                    let real = f64::from(f32::from_le_bytes(*word));

                    if case.scenario == "point_special" {
                        return if ordinal == 0 {
                            [f64::NAN, f64::NAN]
                        } else {
                            [1.0, 0.0]
                        };
                    }

                    [real, real * (ordinal + 1) as f64 / 8.0]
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
                        .map(|stride| stride / 4 * bytes as isize)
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

pub(in crate::correctness) fn rms_cases() -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = Vec::new();
    for dtype in ["c64", "c128"] {
        for (name, shape, rank, tracking, view, weighted) in [
            ("tail", vec![2, 3, 5], 2, 3, false, true),
            ("input_only", vec![2, 7], 1, 1, false, true),
            ("weight_only", vec![2, 7], 1, 2, false, true),
            ("unweighted", vec![2, 7], 1, 1, false, false),
            ("reversed", vec![2, 7], 1, 3, true, true),
            ("empty", vec![0, 7], 1, 3, false, true),
            ("zero_extent", vec![2, 0], 1, 3, false, true),
            ("singleton", vec![1], 1, 3, false, true),
            ("signed_zero_subnormal", vec![2, 3], 1, 3, false, true),
            ("nonfinite", vec![1, 3], 1, 3, false, true),
            ("default_epsilon", vec![2, 3], 1, 3, false, true),
            ("n10_rank_five", vec![2, 1, 2, 1, 4], 1, 3, false, true),
            (
                "n10_heap_rank",
                vec![2, 1, 1, 1, 1, 1, 2, 1, 4],
                1,
                3,
                false,
                true,
            ),
            ("n10_zero_width", vec![2, 1, 2, 1, 0], 1, 3, false, true),
            (
                "n10_expanded_heap_leaf",
                vec![2, 1, 1, 1, 1, 1, 2, 1, 4],
                1,
                3,
                false,
                true,
            ),
        ] {
            let fixture = rms_fixture(
                dtype,
                RmsRow {
                    name,
                    shape: &shape,
                    rank,
                    tracking,
                    view,
                    weighted,
                },
            );

            for order in 0..2 {
                let scenario = format!("complex_{dtype}_rms_{name}");
                let epsilon = if name == "default_epsilon" {
                    if dtype == "c64" {
                        f64::from(f32::EPSILON)
                    } else {
                        f64::EPSILON
                    }
                } else {
                    0.125
                };

                let mut case = order_case(
                    RmsNormValidation::contract(),
                    ("rms_norm", "rms_norm_complex_cpu_scalar", &scenario),
                    OrderSpec {
                        fixture: &fixture,
                        attributes: NormalizationWords([
                            rank as u64,
                            u64::from(weighted),
                            epsilon.to_bits(),
                        ])
                        .encode(),
                        derivative_order: order,
                        seed: None,
                        expected_error: false,
                        checks: if order == 0 {
                            crate::correctness::shipping::FORWARD_CHECKS
                        } else {
                            crate::correctness::shipping::VJP_CHECKS
                        },
                        equivalence: if view {
                            EquivalenceKind::Normalized
                        } else {
                            EquivalenceKind::Direct
                        },
                    },
                );

                case.seed_wide = (order == 1).then(|| {
                    (0..shape.iter().product())
                        .flat_map(|index| {
                            [
                                ((index * 3 % 11) as f64 - 5.0) / 8.0,
                                ((index * 7 % 13) as f64 - 6.0) / 16.0,
                            ]
                        })
                        .collect()
                });

                identify(&mut case);
                cases.push(case);
            }
        }
    }

    Ok(cases)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct RmsRow<'a> {
    name: &'static str,
    shape: &'a [usize],
    rank: usize,
    tracking: u8,
    view: bool,
    weighted: bool,
}

fn rms_fixture(dtype: &str, row: RmsRow<'_>) -> Fixture {
    let RmsRow {
        name,
        shape,
        rank,
        tracking,
        view,
        weighted,
    } = row;

    let bytes = width(dtype);
    let affine = shape[shape.len() - rank..].to_vec();
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, dimensions) in [shape.to_vec(), affine]
        .into_iter()
        .enumerate()
        .take(1 + usize::from(weighted))
    {
        let expanded = ordinal == 0 && name == "n10_expanded_heap_leaf";
        let mut stored_shape = dimensions.clone();
        if expanded {
            stored_shape[0] = 1;
        }

        let values: Vec<_> = (0..stored_shape.iter().product())
            .flat_map(|index| {
                if name == "nonfinite" && ordinal == 0 {
                    return [f64::NAN, f64::INFINITY];
                }
                if name == "signed_zero_subnormal" && ordinal == 0 && index < 2 {
                    return if index == 0 {
                        [-0.0, 0.0]
                    } else {
                        [
                            if dtype == "c64" {
                                f64::from(f32::from_bits(1))
                            } else {
                                f64::from_bits(1)
                            },
                            -0.0,
                        ]
                    };
                }

                let real = 0.5 + (index * 3 % 11) as f64 / 16.0;
                [real, ((index * 7 % 9) as f64 - 4.0) / 32.0]
            })
            .collect();

        let id = format!("rms-{ordinal}");
        bases.push(StorageBase::typed(
            &id,
            dtype,
            (stored_shape.clone(), encode(dtype, &values)),
        ));

        let mut strides = vec![bytes as isize; dimensions.len()];
        let mut stride = bytes as isize;

        for axis in (0..dimensions.len()).rev() {
            strides[axis] = stride;
            stride *= stored_shape[axis] as isize;
        }
        if expanded {
            strides[0] = 0;
        }

        let reversed = view && ordinal == 0;
        let offset = if reversed {
            (dimensions[dimensions.len() - 1] - 1) * bytes
        } else {
            0
        };
        if reversed {
            *strides.last_mut().unwrap() *= -1;
        }

        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: dimensions.clone(),
                byte_strides: strides,
                byte_offset: offset,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: (tracking & (1 << ordinal) != 0).then(|| format!("leaf-{ordinal}")),
                view_recipe: if expanded {
                    ViewRecipe::Expand {
                        shape: dimensions.clone(),
                    }
                } else if reversed {
                    ViewRecipe::Reverse {
                        dim: dimensions.len() - 1,
                    }
                } else {
                    ViewRecipe::Identity
                },
            },
        ));
    }

    Fixture::new(bases, tensors)
}

pub(in crate::correctness) fn rms_ledger_rows() -> Vec<LedgerRow> {
    rms_cases()
        .expect("fixed complex RMS fixtures")
        .iter()
        .map(|case| {
            LedgerRow::new_typed(
                (
                    &case.family,
                    case.derivative_order,
                    &case.path,
                    &case.scenario,
                    crate::correctness::conv::dtype(case),
                ),
                ObligationKind::SupportedDomain,
                (
                    if case.equivalence == "normalized" {
                        ReferenceNote::NormalizedOracle
                    } else {
                        ReferenceNote::Available
                    },
                    checks(case),
                ),
            )
        })
        .collect()
}
