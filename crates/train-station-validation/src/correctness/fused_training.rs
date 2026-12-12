//! Required stateless-training populations in the existing correctness ledger.
use super::{CheckKind, LedgerRow, ReferenceNote, SeedCase};
use crate::contract::{
    AttentionValidation, AttentionWords, CrossEntropyValidation, CrossEntropyWords,
    LayerNormValidation, NormalizationWords, RmsNormValidation,
};
use crate::correctness::cases::{OrderSpec, order_case};
use crate::correctness::norm_edges::norm_rows;
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError,
    ValidationOperation, ViewRecipe,
};

pub(super) const FAMILIES: &[&str] = &[
    "layer_norm",
    "rms_norm",
    "cross_entropy",
    "scaled_dot_product_attention",
];
pub(in crate::correctness) mod exclusion;
mod shapes;
pub(super) struct Row {
    pub(super) name: String,
    pub(super) shapes: Vec<Vec<usize>>,
    pub(super) attributes: Vec<u8>,
    pub(super) tracking: u8,
    pub(super) transposed: bool,
    pub(super) special: u8,
    pub(super) error: bool,
}

fn entropy_rows() -> Vec<Row> {
    let mut rows = Vec::new();

    for width in [1, 7, 33, 1023, 1024, 1025] {
        for (reduction, smoothing) in [(0, 0.0f64), (1, 0.2), (2, 1.0)] {
            rows.push(Row {
                name: format!("classes{width}_reduction{reduction}_smooth{smoothing}"),
                shapes: vec![vec![3, width], vec![3]],
                attributes: CrossEntropyWords([reduction, (-100i64) as u64, smoothing.to_bits()])
                    .encode(),
                tracking: 1,
                transposed: false,
                special: 0,
                error: false,
            });
        }
    }

    for (name, shape, target, special) in [
        ("spatial", vec![2, 7, 3], vec![2, 3], 0),
        ("rank_one", vec![7], vec![], 0),
        ("empty_batch", vec![0, 7], vec![0], 0),
        ("extreme_logits", vec![3, 7], vec![3], 1),
        ("all_ignored", vec![3, 7], vec![3], 4),
        ("ignored_nan", vec![1, 3], vec![1], 3),
    ] {
        rows.push(Row {
            name: name.into(),
            shapes: vec![shape, target],
            attributes: CrossEntropyWords([1, (-100i64) as u64, 0.2f64.to_bits()]).encode(),
            tracking: 1,
            transposed: false,
            special,
            error: false,
        });
    }

    for (name, special) in [
        ("nan_logits", 5),
        ("infinite_logits", 6),
        ("negative_infinite_logits", 7),
        ("seed_infinity", 20),
        ("seed_nan", 21),
        ("seed_negative_zero", 22),
        ("seed_subnormal", 23),
    ] {
        rows.push(Row {
            name: name.into(),
            shapes: vec![vec![3, 7], vec![3]],
            attributes: CrossEntropyWords([1, (-100i64) as u64, 0.0f64.to_bits()]).encode(),
            tracking: 1,
            transposed: false,
            special,
            error: false,
        });
    }

    rows.extend(super::entropy_edges::rows());
    rows.extend(super::entropy_forms::rows());
    rows
}

fn attention_rows() -> Vec<Row> {
    let mut rows = Vec::new();

    for (queries, keys, depth, values) in [
        (1, 1, 1, 1),
        (3, 7, 5, 3),
        (5, 17, 7, 9),
        (2, 1023, 3, 5),
        (2, 1024, 3, 5),
        (2, 1025, 3, 5),
    ] {
        rows.push(Row {
            name: format!("q{queries}_k{keys}_d{depth}_v{values}"),
            shapes: vec![vec![queries, depth], vec![keys, depth], vec![keys, values]],
            attributes: AttentionWords([2, 0, 1.0f64.to_bits()]).encode(),
            tracking: 7,
            transposed: false,
            special: 0,
            error: false,
        });
    }

    for (name, prefix, mask, causal, tracking) in [
        ("broadcast", true, 0, false, 7),
        ("causal", false, 0, true, 7),
        ("bool_mask", false, 1, false, 7),
        ("float_mask", false, 2, false, 15),
        ("query_only", false, 0, false, 1),
        ("value_only", false, 0, false, 4),
    ] {
        let mut shapes = if prefix {
            vec![vec![2, 3, 5], vec![1, 7, 5], vec![7, 4]]
        } else {
            vec![vec![3, 5], vec![7, 5], vec![7, 4]]
        };

        if mask != 0 {
            shapes.push(vec![1, 7]);
        }

        rows.push(Row {
            name: name.into(),
            shapes,
            attributes: AttentionWords([2 | u64::from(causal), mask, 0.5f64.to_bits()]).encode(),
            tracking,
            transposed: false,
            special: 0,
            error: false,
        });
    }

    for (name, query, key, value, mask, special) in [
        ("empty_queries", vec![0, 3], vec![7, 3], vec![7, 4], 0, 0),
        ("empty_keys", vec![3, 5], vec![0, 5], vec![0, 4], 0, 0),
        (
            "empty_values_unused_mask",
            vec![3, 5],
            vec![7, 5],
            vec![7, 0],
            2,
            0,
        ),
        ("zero_contraction", vec![3, 0], vec![7, 0], vec![7, 4], 0, 0),
        ("all_masked", vec![3, 5], vec![7, 5], vec![7, 4], 1, 8),
        (
            "masked_infinite_values",
            vec![3, 5],
            vec![7, 5],
            vec![7, 4],
            1,
            9,
        ),
    ] {
        let mut shapes = vec![query, key, value];

        if mask != 0 {
            shapes.push(vec![1, 7]);
        }

        rows.push(Row {
            name: name.into(),
            shapes,
            attributes: AttentionWords([0, mask, 0]).encode(),
            tracking: if mask == 2 { 15 } else { 7 },
            transposed: false,
            special,
            error: false,
        });
    }

    // dropout_p 0 stays on the packed F32 path. Grouped ratios whose key and
    // value heads are 1 or equal to the query heads match the broadcast oracle;
    // a non-unit proper divisor is checked by the independent scalar oracle.
    rows.push(Row {
        name: "dropout_p0".into(),
        shapes: vec![vec![3, 5], vec![7, 5], vec![7, 4]],
        attributes: AttentionWords([2, 0, 0.5f64.to_bits()])
            .with_dropout_p(0.0)
            .encode(),
        tracking: 7,
        transposed: false,
        special: 0,
        error: false,
    });

    for (name, query_heads, key_value_heads) in [("gqa_ratio_4", 4, 1), ("gqa_equal_heads", 2, 2)] {
        rows.push(Row {
            name: name.into(),
            shapes: vec![
                vec![query_heads, 3, 5],
                vec![key_value_heads, 7, 5],
                vec![key_value_heads, 7, 4],
            ],
            attributes: AttentionWords([2, 0, 0.5f64.to_bits()])
                .with_enable_gqa(true)
                .encode(),
            tracking: 7,
            transposed: false,
            special: 0,
            error: false,
        });
    }

    rows.extend(super::attention_edges::rows());
    rows
}

#[cfg(test)]
mod tests;

fn fixture(family: &str, row: &Row) -> Fixture {
    if family == "cross_entropy" && row.name.starts_with("form_") {
        return super::entropy_forms::fixture(row);
    }

    let flags = if family == "layer_norm" || family == "rms_norm" {
        NormalizationWords::decode(&row.attributes)
            .expect("words")
            .0[1]
    } else {
        0
    };
    let bias_slot = 1 + usize::from(flags & 1 != 0);
    let mut bases = Vec::new();
    let mut tensors = Vec::new();

    for (ordinal, logical) in row.shapes.iter().enumerate() {
        let index = family == "cross_entropy" && ordinal == 1;
        let columns = logical.last().copied().unwrap_or(1);
        let boolean = family == "scaled_dot_product_attention"
            && ordinal == 3
            && AttentionWords::decode(&row.attributes).expect("words").0[1] == 1;
        let mut physical = logical.clone();
        let transposed = row.transposed && ordinal == 0;
        let expanded = row.special == 40 && ordinal == 0;

        if transposed {
            physical.swap(0, 1);
        }

        if expanded {
            physical[0] = 1;
        }

        let count = physical.iter().product::<usize>();

        let bytes = if index {
            let classes = row.shapes[0][usize::from(row.shapes[0].len() > 1)];
            let ignored = CrossEntropyWords::decode(&row.attributes).expect("words").0[1] as i64;
            (0..count)
                .flat_map(|position| {
                    (if row.special == 3 || row.special == 4 || position == 1 {
                        ignored
                    } else {
                        (position % classes) as i64
                    })
                    .to_le_bytes()
                })
                .collect()
        } else if boolean {
            (0..count)
                .map(|index| u8::from(super::attention_edges::allowed(row.special, index, columns)))
                .collect()
        } else {
            (0..count)
                .flat_map(|position| {
                    let value = if let Some(value) =
                        super::norm_edges::value(row.special, ordinal, position)
                    {
                        value
                    } else if let Some(value) = (family == "scaled_dot_product_attention")
                        .then(|| {
                            super::attention_edges::value(row.special, (ordinal, position), columns)
                        })
                        .flatten()
                    {
                        value
                    } else if row.special == 34 && ordinal == 0 {
                        1.0
                    } else if row.special == 35 && ordinal == 0 {
                        0.0
                    } else if row.special == 30 && ordinal == 1 && position == 0 {
                        f32::INFINITY
                    } else if row.special == 31 && ordinal == 1 && position == 1 {
                        f32::NAN
                    } else if row.special == 32 && ordinal == bias_slot && position == 2 {
                        f32::NEG_INFINITY
                    } else if (row.special == 33 && ordinal == bias_slot && position == 1)
                        || (row.special == 5 && ordinal == 0 && position == 0)
                    {
                        f32::NAN
                    } else if row.special == 6 && ordinal == 0 && position == 0 {
                        f32::INFINITY
                    } else if row.special == 7 && ordinal == 0 {
                        f32::NEG_INFINITY
                    } else if row.special == 9 && ordinal == 2 && position == 0 {
                        f32::INFINITY
                    } else if row.special == 3 && ordinal == 0 && position == 0 {
                        f32::NAN
                    } else if row.special == 1 && ordinal == 0 {
                        if position % 2 == 0 { 1e4 } else { -1e4 }
                    } else if ordinal == 0 || family == "scaled_dot_product_attention" {
                        ((position * 7 % 31) as f32 - 15.0) * 0.0625
                    } else if ordinal == 1 {
                        0.75 + (position % 5) as f32 * 0.125
                    } else {
                        (position % 7) as f32 * 0.03125 - 0.125
                    };
                    value.to_le_bytes()
                })
                .collect()
        };

        let width = if index {
            8
        } else if boolean {
            1
        } else {
            4
        };

        let mut stride = width;
        let mut strides = vec![width; physical.len()];
        for axis in (0..physical.len()).rev() {
            strides[axis] = stride;
            stride *= physical[axis] as isize;
        }

        if transposed {
            strides.swap(0, 1);
        }

        if expanded {
            strides[0] = 0;
        }

        let id = format!("training-{ordinal}");
        bases.push(StorageBase::typed(
            &id,
            if index {
                "i64"
            } else if boolean {
                "bool"
            } else {
                "f32"
            },
            (physical, bytes),
        ));
        tensors.push(FixtureTensor::new(
            &id,
            TensorLayout {
                shape: logical.clone(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.clone(),
                leaf_id: (row.tracking & (1 << ordinal) != 0).then_some(id.clone()),
                view_recipe: if transposed {
                    ViewRecipe::Transpose { dim0: 0, dim1: 1 }
                } else if expanded {
                    ViewRecipe::Expand {
                        shape: logical.clone(),
                    }
                } else {
                    ViewRecipe::Identity
                },
            },
        ));
    }

    Fixture::new(bases, tensors)
}

pub(super) fn cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let contract = match family {
        "layer_norm" => LayerNormValidation::contract(),
        "rms_norm" => RmsNormValidation::contract(),
        "cross_entropy" => CrossEntropyValidation::contract(),
        _ => AttentionValidation::contract(),
    };

    let rows = match family {
        "layer_norm" => norm_rows(true),
        "rms_norm" => norm_rows(false),
        "cross_entropy" => entropy_rows(),
        _ => attention_rows(),
    };

    let mut cases = Vec::new();
    for row in rows {
        let fixture = fixture(family, &row);
        let path = super::training_paths::baseline(family, &fixture, &row.attributes)?;

        let output_count = if family == "cross_entropy" {
            if CrossEntropyWords::decode(&row.attributes)?.0[0] == 0 {
                super::entropy_forms::loss_numel(&row.shapes[0])
            } else {
                1
            }
        } else if row.error {
            0
        } else if family == "scaled_dot_product_attention" {
            let prefix = super::oracle::training_attention::output_shape(&row.shapes);
            prefix.iter().product()
        } else {
            row.shapes[0].iter().product()
        };

        for derivative_order in if row.error || super::norm_edges::forward_only(family, &row.name) {
            0..1
        } else {
            0..2
        } {
            cases.push(order_case(
                contract,
                (family, &path, &row.name),
                OrderSpec {
                    fixture: &fixture,
                    attributes: row.attributes.clone(),
                    derivative_order,
                    seed: (derivative_order == 1).then(|| {
                        (0..output_count)
                            .map(|index| match row.special {
                                20 => f32::INFINITY,
                                21 => f32::NAN,
                                22 => -0.0,
                                23 => f32::from_bits(1),
                                _ => ((index % 7) as f32 - 3.0) * 0.125,
                            })
                            .collect()
                    }),
                    expected_error: row.error,
                    checks: checks(&row.name, derivative_order, row.error),
                    equivalence: exclusion::equivalence(family, &row.name, derivative_order),
                },
            ));
        }
    }

    cases.extend(shapes::cases(family)?);
    Ok(cases)
}

/// The checks one scenario owes: a refusal's error kind, a forward value, or a seeded VJP
/// (with finite differences at the smooth reference points).
fn checks(scenario: &str, derivative_order: u32, error: bool) -> &'static [CheckKind] {
    if error {
        super::shipping::ERROR_CHECKS
    } else if derivative_order == 0 {
        super::shipping::FORWARD_CHECKS
    } else if matches!(scenario, "rows3_width7" | "spatial" | "q3_k7_d5_v3") {
        super::shipping::VJP_FD_CHECKS
    } else {
        super::shipping::VJP_CHECKS
    }
}

pub(super) fn ledger_rows() -> Vec<LedgerRow> {
    FAMILIES
        .iter()
        .flat_map(|family| {
            cases(family)
                .expect("fixed training fixtures")
                .into_iter()
                .map(|case| {
                    LedgerRow::new_typed(
                        (
                            &case.family,
                            case.derivative_order,
                            &case.path,
                            &case.scenario,
                            "f32",
                        ),
                        exclusion::obligation(&case),
                        (
                            ReferenceNote::Available,
                            checks(&case.scenario, case.derivative_order, case.expected_error),
                        ),
                    )
                })
        })
        .collect()
}
