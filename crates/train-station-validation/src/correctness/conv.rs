//! Convolution's required native, oracle, selective-gradient and layout population.
use train_station::Tensor;

pub(in crate::correctness) use super::conv_edges::{checks, dtype};

use super::{LedgerRow, ObligationKind, ReferenceNote, SeedCase};
use crate::contract::{Conv1dValidation, Conv2dValidation, ConvWords};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{OrderSpec, order_case};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

/// One convolution scenario: shapes, attributes, which operands are gradient leaves (bit 0 input,
/// bit 1 weight, bit 2 bias) and an optional storage view, bias, explicit values, cotangent and
/// expected refusal.
pub(in crate::correctness) struct Row {
    pub name: &'static str,
    pub input: Vec<usize>,
    pub weight: Vec<usize>,
    pub words: ConvWords,
    pub tracking: u8,
    pub view: u8,
    pub error: bool,
    pub has_bias: bool,
    /// A bias shape other than `[Co]`, for a refused scenario.
    pub bias_shape: Option<Vec<usize>>,
    /// Explicit values of the input, weight and bias, in place of the generated ones.
    pub data: Option<[Vec<f32>; 3]>,
    pub seed: Option<Vec<f32>>,
    pub refusal: Option<train_station::ErrorKind>,
}

impl Row {
    /// A tracked, biased scenario with default attributes and generated values.
    pub fn new(name: &'static str, input: Vec<usize>, weight: Vec<usize>) -> Self {
        Self {
            name,
            input,
            weight,
            words: ConvWords::default(),
            tracking: 7,
            view: 0,
            error: false,
            has_bias: true,
            bias_shape: None,
            data: None,
            seed: None,
            refusal: None,
        }
    }
}

fn rows(family: &str) -> Vec<Row> {
    let dimension = if family == "conv1d" { 1 } else { 2 };
    let input = if dimension == 1 {
        vec![1, 4, 7]
    } else {
        vec![1, 4, 5, 7]
    };

    let weight = if dimension == 1 {
        vec![6, 2, 3]
    } else {
        vec![6, 2, 2, 3]
    };

    let words = ConvWords([1, 1, 1, 1, 1, 1, 2, 0]);

    let row = |name, tracking, view, error| Row {
        words,
        tracking,
        view,
        error,
        ..Row::new(name, input.clone(), weight.clone())
    };

    let mut rows = vec![
        row("grouped_bias", 7, 0, false),
        row("input_only", 1, 0, false),
        row("weight_only", 2, 0, false),
        row("bias_only", 4, 0, false),
        row("channels_last", 7, 1, false),
        row("reversed", 7, 2, false),
        row("offset", 7, 3, false),
        row("strided_weight", 7, 4, false),
    ];

    for (name, stride, dilation, mode) in [
        ("stride", [2, 1], [1, 1], 0),
        ("dilation", [1, 1], [2, 2], 0),
        ("same_even", [1, 1], [1, 1], 1),
        ("valid", [1, 1], [1, 1], 2),
    ] {
        let mut next = row(name, 7, 0, false);
        next.words.0[0..2].copy_from_slice(&stride);
        next.words.0[4..6].copy_from_slice(&dilation);
        next.words.0[7] = mode;
        rows.push(next);
    }

    let mut depthwise = row("depthwise", 7, 0, false);
    depthwise.weight[1] = 1;
    depthwise.weight[0] = 8;
    depthwise.words.0[6] = 4;
    rows.push(depthwise);

    let mut pointwise = row("pointwise", 7, 0, false);
    pointwise.weight[2..].fill(1);
    rows.push(pointwise);

    let mut unbatched = row("unbatched", 7, 0, false);
    unbatched.input.remove(0);
    rows.push(unbatched);

    let mut empty = row("empty_batch", 7, 0, false);
    empty.input[0] = 0;
    rows.push(empty);

    let mut zero_channels = row("zero_channels", 7, 0, false);
    zero_channels.input[1] = 0;
    zero_channels.weight[1] = 0;
    rows.push(zero_channels);

    let mut packed = row("packed", 7, 0, false);
    packed.input = if dimension == 1 {
        vec![1, 65, 129]
    } else {
        vec![1, 65, 11, 13]
    };
    packed.weight = if dimension == 1 {
        vec![33, 65, 1]
    } else {
        vec![33, 65, 1, 1]
    };
    packed.words = ConvWords::default();
    rows.push(packed);

    let mut large_k = row("large_k", 7, 0, false);
    large_k.input = if dimension == 1 {
        vec![1, 129, 9]
    } else {
        vec![1, 129, 5, 7]
    };
    large_k.weight = if dimension == 1 {
        vec![35, 129, 3]
    } else {
        vec![35, 129, 3, 3]
    };
    large_k.words = ConvWords::default();
    rows.push(large_k);

    let mut packed_channels = row("packed_channels_last", 7, 1, false);
    packed_channels.input = if dimension == 1 {
        vec![1, 129, 33]
    } else {
        vec![1, 129, 5, 7]
    };
    packed_channels.weight = if dimension == 1 {
        vec![35, 129, 3]
    } else {
        vec![35, 129, 3, 3]
    };
    packed_channels.words = ConvWords::default();
    rows.push(packed_channels);

    let mut large_n = row("large_n", 7, 0, false);
    large_n.input = if dimension == 1 {
        vec![1, 17, 33]
    } else {
        vec![1, 17, 5, 7]
    };
    large_n.weight = if dimension == 1 {
        vec![513, 17, 1]
    } else {
        vec![513, 17, 1, 1]
    };
    large_n.words = ConvWords::default();
    rows.push(large_n);

    for name in ["point_special", "seed_special"] {
        let mut special = row(name, 7, 0, false);
        special.input = if dimension == 1 {
            vec![1, 1, 7]
        } else {
            vec![1, 1, 1, 7]
        };
        special.weight = if dimension == 1 {
            vec![1, 1, 1]
        } else {
            vec![1, 1, 1, 1]
        };
        special.words = ConvWords::default();
        rows.push(special);
    }

    for name in ["padded_inf_weight", "strided_inf_weight"] {
        let padded = name == "padded_inf_weight";
        let mut special = row(name, 7, 0, false);
        special.input = if dimension == 1 {
            vec![1, 1, 3]
        } else {
            vec![1, 1, 3, 3]
        };
        special.weight = vec![1; dimension + 2];

        if padded {
            special.weight[2..].fill(3);
        }
        special.words = ConvWords::default();
        if padded {
            special.words.0[2..4].fill(1);
        } else {
            special.words.0[0..2].fill(2);
        }

        rows.push(special);
    }

    for (name, index, value) in [
        ("zero_stride", 0, 0),
        ("zero_dilation", 4, 0),
        ("zero_groups", 6, 0),
        ("bad_groups", 6, 3),
    ] {
        let mut invalid = row(name, 0, 0, true);
        invalid.words.0[index] = value;
        rows.push(invalid);
    }

    let mut same_stride = row("same_stride", 0, 0, true);
    same_stride.words.0[7] = 1;
    same_stride.words.0[0] = 2;
    rows.push(same_stride);

    rows.extend(if family == "conv1d" {
        super::conv_edges::rows_1d()
    } else {
        super::conv_edges::rows_2d()
    });

    rows
}

impl Row {
    /// The bias shape: a `[Co]` vector unless the scenario overrides it.
    fn bias_shape(&self) -> Option<Vec<usize>> {
        self.has_bias.then(|| {
            self.bias_shape
                .clone()
                .unwrap_or_else(|| vec![self.weight[0]])
        })
    }
}

fn values(len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| ((index * 11 % 29) as f32 - 14.) / 16.)
        .collect()
}

fn special_values() -> Vec<f32> {
    vec![
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -0.,
        0.,
        f32::from_bits(1),
        -f32::from_bits(1),
    ]
}

fn fixture(row: &Row) -> Result<Fixture, ValidationError> {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    let bias_shape = row.bias_shape();
    let operands = [Some(&row.input), Some(&row.weight), bias_shape.as_ref()];

    for (ordinal, logical) in operands.into_iter().flatten().enumerate() {
        let id = format!("conv-{ordinal}");
        let mut physical = logical.clone();
        let rank = logical.len();
        let channel = if rank == 4 { 1 } else { 0 };
        let is_channel_last = row.view == 1 && ordinal == 0;
        let mut offset = 0;

        let recipe = if is_channel_last {
            physical.remove(channel);
            physical.push(logical[channel]);
            let dims = if rank == 4 {
                vec![0, 3, 1, 2]
            } else {
                vec![2, 0, 1]
            };
            // Conv1d rank 3 is NCW, so NWC -> NCW.
            let dims = if row.input.len() == 3 && row.weight.len() == 3 {
                vec![0, 2, 1]
            } else {
                dims
            };

            if row.weight.len() == 3 {
                physical = vec![logical[0], logical[2], logical[1]];
            }

            ViewRecipe::Permute { dims }
        } else if (row.view == 2 && ordinal == 0) || (row.view == 4 && ordinal == 1) {
            ViewRecipe::Reverse { dim: rank - 1 }
        } else if row.view == 3 && ordinal == 0 {
            physical[0] += 1;
            offset = logical[1..].iter().product::<usize>() * 4;

            ViewRecipe::Slice {
                dim: 0,
                start: 1,
                end: physical[0],
            }
        } else {
            ViewRecipe::Identity
        };

        let mut strides = vec![4isize; physical.len()];
        let mut next = 4;

        for axis in (0..physical.len()).rev() {
            strides[axis] = next;
            next *= physical[axis] as isize;
        }

        let logical_strides = match &recipe {
            ViewRecipe::Permute { dims } => {
                dims.iter().map(|&axis| strides[axis as usize]).collect()
            }
            ViewRecipe::Reverse { dim } => {
                offset = (logical[*dim] - 1) * strides[*dim] as usize;
                strides[*dim] = -strides[*dim];
                strides
            }
            _ => strides,
        };

        let data = if let Some(data) = &row.data {
            data[ordinal].clone()
        } else if row.name == "point_special" {
            match ordinal {
                0 => special_values(),
                1 => vec![1.],
                _ => vec![0.],
            }
        } else if matches!(row.name, "padded_inf_weight" | "strided_inf_weight") {
            vec![
                match ordinal {
                    0 => 1.,
                    1 => f32::INFINITY,
                    _ => 0.,
                };
                physical.iter().product()
            ]
        } else if row.name == "seed_special" && ordinal > 0 {
            vec![0.]
        } else {
            values(physical.iter().product())
        };

        let bytes = data.into_iter().flat_map(f32::to_le_bytes).collect();
        bases.push(StorageBase::new(&id, physical, bytes));

        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: logical.clone(),
                byte_strides: logical_strides,
                byte_offset: offset,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: (row.tracking & (1 << ordinal) != 0).then(|| format!("leaf-{ordinal}")),
                view_recipe: recipe,
            },
        ));
    }
    Ok(Fixture::new(bases, tensors))
}

fn output(
    family: &str,
    words: ConvWords,
    inputs: &[Tensor],
) -> Result<Vec<Tensor>, ValidationError> {
    if family == "conv1d" {
        Conv1dValidation::candidate(&words, inputs)
    } else {
        Conv2dValidation::candidate(&words, inputs)
    }
}

fn f32_cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let contract = if family == "conv1d" {
        Conv1dValidation::contract()
    } else {
        Conv2dValidation::contract()
    };

    let path = format!("{family}_cpu_scalar");
    let mut cases = Vec::new();

    for row in rows(family) {
        let fixture = fixture(&row)?;

        let checks = if row.error {
            super::shipping::ERROR_CHECKS
        } else {
            super::shipping::FORWARD_CHECKS
        };

        let mut forward = order_case(
            contract,
            (family, &path, row.name),
            OrderSpec {
                fixture: &fixture,
                attributes: row.words.encode(),
                derivative_order: 0,
                seed: None,
                expected_error: row.error,
                checks,
                equivalence: if row.view == 2 || row.view == 4 {
                    EquivalenceKind::Normalized
                } else {
                    EquivalenceKind::Direct
                },
            },
        );

        forward.expected_error_kind = row.refusal;
        cases.push(forward);

        if row.error {
            continue;
        }

        let inputs = fixture.import()?;
        let count = output(family, row.words, &inputs)?[0].numel();

        let checks = if row.name == "grouped_bias" {
            super::shipping::VJP_FD_CHECKS
        } else {
            super::shipping::VJP_CHECKS
        };

        cases.push(order_case(
            contract,
            (family, &path, row.name),
            OrderSpec {
                fixture: &fixture,
                attributes: row.words.encode(),
                derivative_order: 1,
                seed: Some(if let Some(seed) = &row.seed {
                    seed.clone()
                } else if row.name == "seed_special" {
                    special_values()
                } else {
                    values(count)
                }),
                expected_error: false,
                checks,
                equivalence: if row.view == 2 || row.view == 4 {
                    EquivalenceKind::Normalized
                } else {
                    EquivalenceKind::Direct
                },
            },
        ));
    }
    Ok(cases)
}

pub(super) fn source_cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = f32_cases(family)?;
    let complex = super::conv_edges::complex_cases(&cases);
    let typed = super::conv_edges::dtype_cases(&cases);
    cases.extend(typed);
    cases.extend(complex);
    Ok(cases)
}

pub(super) fn cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = source_cases(family)?;

    for case in &mut cases {
        if super::conv_edges::native_layout_divergence(case) {
            case.equivalence = EquivalenceKind::WorkspaceDivergence.as_str();
        } else if super::conv_edges::native_expected_normalization(case) {
            case.equivalence = EquivalenceKind::Normalized.as_str();
        }
    }

    Ok(cases)
}

pub(super) fn ledger_rows() -> Vec<LedgerRow> {
    ["conv1d", "conv2d"]
        .into_iter()
        .flat_map(|family| {
            cases(family)
                .expect("valid fixed convolution fixtures")
                .into_iter()
                .map(|case| {
                    LedgerRow::new_typed(
                        (
                            &case.family,
                            case.derivative_order,
                            &case.path,
                            &case.scenario,
                            dtype(&case),
                        ),
                        if super::conv_edges::native_layout_divergence(&case) {
                            ObligationKind::WorkspaceDivergence
                        } else {
                            ObligationKind::SupportedDomain
                        },
                        (
                            if case.equivalence == EquivalenceKind::Normalized.as_str()
                                || super::conv_edges::native_layout_divergence(&case)
                            {
                                ReferenceNote::NormalizedOracle
                            } else {
                                ReferenceNote::Available
                            },
                            checks(&case),
                        ),
                    )
                })
        })
        .collect()
}

#[cfg(test)]
mod tests;
