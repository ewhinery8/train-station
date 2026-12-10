//! Operand storage and lifetimes: transposed, offset, expanded and permuted operands read in
//! logical order, an invalid producer fails and a retry succeeds, and the output is fresh.
use train_station::{CrossEntropyOptions, ErrorKind, LossReduction, SliceRange, Tensor};

use super::{
    Call, REDUCTIONS, assert_call, assert_outputs, bits, finite, float_tensor, index_tensor,
    options, runtimes,
};

/// The call whose logical operands are `logits` and `target`, with `option` options.
fn call(
    (logits, values): (&[usize], Vec<f32>),
    (target, indices): (&[usize], Vec<i64>),
    option: CrossEntropyOptions,
) -> Call {
    Call {
        logits: (logits.to_vec(), values),
        target: (target.to_vec(), indices),
        options: option,
        default: false,
    }
}

/// Checks a strided call against its definition and against the packed call bit for bit.
fn assert_strided(label: &str, (strided, target): (&Tensor, &Tensor), logical: &Call) {
    let output = strided
        .cross_entropy_with(target, logical.options)
        .unwrap_or_else(|error| panic!("{label}: {error}"));
    assert_outputs(
        label,
        &output,
        (&logical.output_shape(), &logical.expected()),
    );
    assert_eq!(bits(&output), bits(&logical.run()), "{label}: packed bits");
}

#[test]
fn transposed_offset_expanded_and_permuted_operands_read_in_logical_order() {
    let stored = finite(120, 5);

    for runtime in runtimes() {
        runtime.enter(|| {
            for reduction in REDUCTIONS {
                let option = options(reduction, -100, 0.15);
                // Logits stored [7, 6] and transposed to [6, 7].
                let logits = float_tensor(&stored[..42], &[7, 6])
                    .transpose(0, 1)
                    .unwrap();
                let values: Vec<f32> = (0..42)
                    .map(|flat| stored[(flat % 7) * 6 + flat / 7])
                    .collect();
                let indices = vec![0i64, 6, -100, 3, 1, 6];
                let logical = call((&[6, 7], values), (&[6], indices.clone()), option);
                assert_strided(
                    "transposed",
                    (&logits, &index_tensor(&indices, &[6])),
                    &logical,
                );

                // A contiguous slice of rows at a byte offset, with a target slice at an offset.
                let rows = float_tensor(&stored[..56], &[8, 7])
                    .slice(0, SliceRange::new(3, 7))
                    .unwrap();
                let wide = index_tensor(&[9, 9, 2, 5, 0, 4, 9, 9], &[8]);
                let picked = wide.slice(0, SliceRange::new(2, 6)).unwrap();
                let logical = call(
                    (&[4, 7], stored[21..49].to_vec()),
                    (&[4], vec![2, 5, 0, 4]),
                    option,
                );
                assert_strided("offset", (&rows, &picked), &logical);

                // A stride-zero expanded logits row and an expanded scalar target.
                let row = float_tensor(&stored[..5], &[1, 5]).expand(&[4, 5]).unwrap();
                let one = Tensor::scalar(3i64).unwrap().expand(&[4]).unwrap();
                let logical = call(
                    (&[4, 5], (0..20).map(|flat| stored[flat % 5]).collect()),
                    (&[4], vec![3; 4]),
                    option,
                );
                assert_strided("expanded", (&row, &one), &logical);

                // A target selected from the columns of a store, and a transposed spatial target.
                let pairs = index_tensor(&[1, 9, 0, 9, 2, 9, 1, 9], &[4, 2]);
                let column = pairs.select(1, 0).unwrap();
                let logical = call(
                    (&[4, 5], stored[..20].to_vec()),
                    (&[4], vec![1, 0, 2, 1]),
                    option,
                );
                assert_strided(
                    "selected target",
                    (&float_tensor(&stored[..20], &[4, 5]), &column),
                    &logical,
                );
                let spatial_target = index_tensor(&[0, 2, 1, 0, 1, 2], &[3, 2])
                    .transpose(0, 1)
                    .unwrap();
                let flat: Vec<f32> = stored[..2 * 3 * 3].to_vec();
                let logical = call(
                    (&[2, 3, 3], flat.clone()),
                    (&[2, 3], vec![0, 1, 1, 2, 0, 2]),
                    option,
                );
                assert_strided(
                    "transposed target",
                    (&float_tensor(&flat, &[2, 3, 3]), &spatial_target),
                    &logical,
                );

                // A permuted rank-3 input whose class axis is the middle one.
                let cube = float_tensor(&stored[..24], &[4, 3, 2])
                    .permute(&[1, 0, 2])
                    .unwrap();
                let values: Vec<f32> = (0..24)
                    .map(|flat| {
                        let (batch, class, position) = (flat / 8, (flat / 2) % 4, flat % 2);
                        stored[class * 6 + batch * 2 + position]
                    })
                    .collect();
                let indices = vec![0i64, 3, 1, 2, -100, 3];
                let logical = call((&[3, 4, 2], values), (&[3, 2], indices.clone()), option);
                assert_strided(
                    "permuted",
                    (&cube, &index_tensor(&indices, &[3, 2])),
                    &logical,
                );
            }
        });
    }
}

#[test]
fn the_output_is_fresh_storage_and_the_operands_are_unchanged() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let call = Call::form((&[3, 4], 0), options(LossReduction::None, -100, 0.1), 1);
            let logits = float_tensor(&call.logits.1, &[3, 4]);
            let target = index_tensor(&call.target.1, &[3]);
            let first = logits.cross_entropy_with(&target, call.options).unwrap();
            let before = bits(&first);

            // A second call and a repeated read leave results and operands intact.
            let second = logits.cross_entropy_with(&target, call.options).unwrap();
            assert_eq!(bits(&second), before);
            assert_eq!(bits(&first), before);
            assert_eq!(logits.to_vec::<f32>().unwrap(), call.logits.1);
            assert_eq!(target.to_vec::<i64>().unwrap(), call.target.1);
            assert_call("repeat", &call);
        });
    }
}

#[test]
fn an_invalid_producer_fails_on_any_operand_and_a_retry_succeeds() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let classes = index_tensor(&[2, 0, 1, 2], &[4]);
            let bad_index = index_tensor(&[0, 1, 2, 9], &[4]);
            let good_index = index_tensor(&[3, 2, 1, 0], &[4]);
            let logits = float_tensor(
                &[1.0, 2.0, 4.0, 8.0, 0.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.5, 2.0],
                &[4, 3],
            );
            let bad_logits = source.gather(0, &bad_index).unwrap();
            let bad_target = classes.gather(0, &bad_index).unwrap();

            for operand in 0..2 {
                let outcome = match operand {
                    0 => bad_logits
                        .unsqueeze(1)
                        .unwrap()
                        .expand(&[4, 3])
                        .unwrap()
                        .cross_entropy(&classes),
                    _ => logits.cross_entropy(&bad_target),
                }
                .and_then(|loss| loss.to_vec::<f32>().map(|_| ()));
                assert_eq!(
                    outcome.unwrap_err().kind(),
                    ErrorKind::Index,
                    "operand {operand}"
                );
            }

            let good_target = classes.gather(0, &good_index).unwrap();
            let good_logits = source.gather(0, &good_index).unwrap();
            let call = call(
                (&[4, 3], logits.to_vec::<f32>().unwrap()),
                (&[4], vec![2, 1, 0, 2]),
                CrossEntropyOptions::new(),
            );

            let output = logits.cross_entropy(&good_target).unwrap();
            assert_outputs("retry", &output, (&[], &call.expected()));
            assert_eq!(good_logits.to_vec::<f32>().unwrap(), [4.0, 3.0, 2.0, 1.0]);
            assert_eq!(source.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
        });
    }
}
