//! Operand storage and lifetimes: transposed, offset, expanded, selected and permuted operands
//! read in logical order, an invalid producer fails and a retry succeeds, and the output is fresh.
use train_station::{Bool, ErrorKind, SliceRange, Tensor};

use super::{
    Call, KernelRuntime, MaskValues, Operand, assert_call, assert_values, bits, finite,
    float_tensor, runtimes_by_kernel,
};

/// A logical operand over `values` read in row-major order.
fn operand(shape: &[usize], values: Vec<f32>) -> Operand {
    Operand {
        shape: shape.to_vec(),
        values,
    }
}

/// Checks the strided operands built by `build` (inside each runtime) against the definition of
/// the `logical` call and against the packed call bit for bit.
fn assert_views(
    runtimes: &[KernelRuntime],
    (label, logical): (&str, &Call),
    build: impl Fn(&[Tensor]) -> Vec<Tensor>,
) {
    let expected = logical.expected();
    for (name, runtime) in runtimes {
        runtime.enter(|| {
            let tensors = build(&logical.tensors());
            let output = logical
                .apply(&tensors)
                .unwrap_or_else(|error| panic!("{label} {name:?}: {error}"));

            assert_values(
                &format!("{label} {name:?}"),
                &output.to_vec::<f32>().unwrap(),
                &expected,
            );
            assert_eq!(
                bits(&output),
                bits(&logical.run()),
                "{label} {name:?}: packed bits"
            );
        });
    }
}

#[test]
fn transposed_offset_expanded_selected_and_permuted_operands_read_in_logical_order() {
    let runtimes = runtimes_by_kernel();
    let stored = finite(400, 5);

    // A key stored [5, 7] and transposed to [7, 5].
    let key_values: Vec<f32> = (0..35)
        .map(|flat| stored[(flat % 5) * 7 + flat / 5])
        .collect();
    let logical = Call {
        key: operand(&[7, 5], key_values),
        ..Call::form((&[3, 5], &[7, 5], &[7, 4]), 1)
    };
    assert_views(&runtimes, ("transposed key", &logical), |base| {
        let key = float_tensor(&stored[..35], &[5, 7]);
        vec![
            base[0].clone(),
            key.transpose(0, 1).unwrap(),
            base[2].clone(),
        ]
    });

    // A query at a row offset and a value at a column offset of wider stores.
    let logical = Call {
        query: operand(&[3, 5], stored[15..30].to_vec()),
        value: operand(
            &[7, 4],
            (0..28)
                .map(|flat| stored[(flat / 4) * 8 + 2 + flat % 4])
                .collect(),
        ),
        ..Call::form((&[3, 5], &[7, 5], &[7, 4]), 2)
    };
    assert_views(&runtimes, ("offset query and value", &logical), |base| {
        let query = float_tensor(&stored[..40], &[8, 5]);
        let value = float_tensor(&stored[..56], &[7, 8]);
        vec![
            query.slice(0, SliceRange::new(3, 6)).unwrap(),
            base[1].clone(),
            value.slice(1, SliceRange::new(2, 6)).unwrap(),
        ]
    });

    // A stride-zero expanded key batch and value, and a permuted query prefix.
    let logical = Call {
        key: operand(&[2, 7, 5], (0..70).map(|flat| stored[flat % 35]).collect()),
        value: operand(
            &[2, 7, 4],
            (0..56).map(|flat| stored[100 + flat % 28]).collect(),
        ),
        query: operand(
            &[2, 3, 5],
            (0..30)
                .map(|flat| {
                    let (batch, row, depth) = (flat / 15, (flat / 5) % 3, flat % 5);
                    stored[200 + row * 10 + batch * 5 + depth]
                })
                .collect(),
        ),
        ..Call::form((&[2, 3, 5], &[2, 7, 5], &[2, 7, 4]), 3)
    };
    assert_views(&runtimes, ("expanded, permuted", &logical), |_| {
        let key = float_tensor(&stored[..35], &[1, 7, 5]);
        let value = float_tensor(&stored[100..128], &[1, 7, 4]);
        let query = float_tensor(&stored[200..230], &[3, 2, 5]);
        vec![
            query.permute(&[1, 0, 2]).unwrap(),
            key.expand(&[2, 7, 5]).unwrap(),
            value.expand(&[2, 7, 4]).unwrap(),
        ]
    });

    // A query selected from a higher-rank store.
    let logical = Call {
        query: operand(&[2, 5], stored[110..120].to_vec()),
        ..Call::form((&[2, 5], &[7, 5], &[7, 4]), 4)
    };
    assert_views(&runtimes, ("selected query", &logical), |base| {
        let cube = float_tensor(&stored[100..130], &[3, 2, 5]);
        vec![cube.select(0, 1).unwrap(), base[1].clone(), base[2].clone()]
    });
}

#[test]
fn transposed_offset_and_expanded_masks_read_in_logical_order() {
    let runtimes = runtimes_by_kernel();
    let stored = finite(100, 6);
    let flags: Vec<bool> = (0..21).map(|index| index % 4 != 1).collect();
    let base = Call::form((&[3, 5], &[7, 5], &[7, 4]), 7);
    let boolean = |values: &[bool], shape: &[usize]| {
        Tensor::from_iter(values.iter().map(|&flag| Bool(u8::from(flag))), shape).unwrap()
    };

    // A float mask stored [7, 3] and transposed, one sliced at an offset, one expanded.
    let transposed: Vec<f32> = (0..21)
        .map(|flat| stored[(flat % 7) * 3 + flat / 7])
        .collect();
    let mut logical = base.clone();
    logical.mask = Some((vec![3, 7], MaskValues::Float(transposed)));
    assert_views(&runtimes, ("transposed float mask", &logical), |tensors| {
        let mask = float_tensor(&stored[..21], &[7, 3])
            .transpose(0, 1)
            .unwrap();
        vec![
            tensors[0].clone(),
            tensors[1].clone(),
            tensors[2].clone(),
            mask,
        ]
    });

    let mut logical = base.clone();
    logical.mask = Some((vec![3, 7], MaskValues::Float(stored[7..28].to_vec())));
    assert_views(&runtimes, ("offset float mask", &logical), |tensors| {
        let mask = float_tensor(&stored[..42], &[6, 7]);
        let mask = mask.slice(0, SliceRange::new(1, 4)).unwrap();
        vec![
            tensors[0].clone(),
            tensors[1].clone(),
            tensors[2].clone(),
            mask,
        ]
    });

    let mut logical = base.clone();
    logical.mask = Some((
        vec![3, 7],
        MaskValues::Float((0..21).map(|flat| stored[flat % 7]).collect()),
    ));
    assert_views(&runtimes, ("expanded float mask", &logical), |tensors| {
        let mask = float_tensor(&stored[..7], &[1, 7]).expand(&[3, 7]).unwrap();
        vec![
            tensors[0].clone(),
            tensors[1].clone(),
            tensors[2].clone(),
            mask,
        ]
    });

    // The same storages for a Boolean mask.
    let mut logical = base.clone();
    let swapped: Vec<bool> = (0..21)
        .map(|flat| flags[(flat % 7) * 3 + flat / 7])
        .collect();
    logical.mask = Some((vec![3, 7], MaskValues::Bool(swapped)));
    assert_views(&runtimes, ("transposed bool mask", &logical), |tensors| {
        let mask = boolean(&flags, &[7, 3]).transpose(0, 1).unwrap();
        vec![
            tensors[0].clone(),
            tensors[1].clone(),
            tensors[2].clone(),
            mask,
        ]
    });

    let mut logical = base.clone();
    logical.mask = Some((
        vec![3, 7],
        MaskValues::Bool((0..21).map(|flat| flags[flat % 7]).collect()),
    ));
    assert_views(&runtimes, ("expanded bool mask", &logical), |tensors| {
        let mask = boolean(&flags[..7], &[1, 7]).expand(&[3, 7]).unwrap();
        vec![
            tensors[0].clone(),
            tensors[1].clone(),
            tensors[2].clone(),
            mask,
        ]
    });
}

#[test]
fn the_output_is_fresh_storage_and_the_operands_are_unchanged() {
    let runtimes = runtimes_by_kernel();
    let call = Call::form((&[3, 5], &[7, 5], &[7, 4]), 8).with_float_mask(&[3, 7], 3);
    for (name, runtime) in &runtimes {
        runtime.enter(|| {
            let tensors = call.tensors();
            let first = call.apply(&tensors).unwrap();
            let before = bits(&first);

            // A second call and a repeated read leave results and operands intact.
            let second = call.apply(&tensors).unwrap();
            assert_eq!(bits(&second), before, "{name:?}");
            assert_eq!(bits(&first), before, "{name:?}");
            assert_eq!(tensors[0].to_vec::<f32>().unwrap(), call.query.values);
            assert_eq!(tensors[1].to_vec::<f32>().unwrap(), call.key.values);
            assert_eq!(tensors[2].to_vec::<f32>().unwrap(), call.value.values);
        });
    }
    assert_call(&runtimes, "repeat", &call);
}

#[test]
fn an_invalid_producer_fails_on_any_operand_and_a_retry_succeeds() {
    let runtimes = runtimes_by_kernel();
    let call = Call::form((&[3, 2], &[4, 2], &[4, 3]), 9).with_float_mask(&[3, 4], 1);
    for (name, runtime) in &runtimes {
        runtime.enter(|| {
            let tensors = call.tensors();
            let flat = |tensor: &Tensor| tensor.reshape(&[tensor.numel()]).unwrap();
            let index = |valid: bool, count: usize| {
                let values: Vec<i64> = (0..count as i64)
                    .map(|position| if valid || position != 1 { position } else { 99 })
                    .collect();
                Tensor::from_iter(values, &[count]).unwrap()
            };

            for operand in 0..4 {
                let broken: Vec<Tensor> = tensors
                    .iter()
                    .enumerate()
                    .map(|(position, tensor)| {
                        if position != operand {
                            return tensor.clone();
                        }
                        let gathered = flat(tensor)
                            .gather(0, &index(false, tensor.numel()))
                            .unwrap();
                        gathered.reshape(tensor.shape()).unwrap()
                    })
                    .collect();

                let outcome = call
                    .apply(&broken)
                    .and_then(|output| output.to_vec::<f32>().map(|_| ()));
                assert_eq!(
                    outcome.unwrap_err().kind(),
                    ErrorKind::Index,
                    "{name:?}: operand {operand}"
                );

                // The valid gather of the same operand succeeds and equals the definition.
                let repaired: Vec<Tensor> = tensors
                    .iter()
                    .enumerate()
                    .map(|(position, tensor)| {
                        if position != operand {
                            return tensor.clone();
                        }
                        let gathered = flat(tensor)
                            .gather(0, &index(true, tensor.numel()))
                            .unwrap();
                        gathered.reshape(tensor.shape()).unwrap()
                    })
                    .collect();

                let output = call.apply(&repaired).unwrap();
                assert_values("retry", &output.to_vec::<f32>().unwrap(), &call.expected());
            }
        });
    }
}
