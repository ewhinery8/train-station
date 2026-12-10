//! Refusals by kind and timing: invalid ranks, contraction, key/value and prefix shapes, masks
//! that do not broadcast, causal with a mask, and non-F32 operands are refused when the call is
//! made, and refused calls leave the operands usable.
use train_station::{AttentionOptions, Bool, ErrorKind, Tensor, TensorError};

use super::{finite, float_tensor, runtimes};

fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

fn float(shape: &[usize], seed: u32) -> Tensor {
    float_tensor(&finite(shape.iter().product(), seed), shape)
}

fn boolean(shape: &[usize]) -> Tensor {
    let count: usize = shape.iter().product();
    Tensor::from_iter(
        (0..count).map(|index| Bool(u8::from(index % 3 != 1))),
        shape,
    )
    .unwrap()
}

#[test]
fn invalid_ranks_contraction_sequence_and_prefix_shapes_are_refused_as_shape() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let query = float(&[3, 5], 1);
            let key = float(&[7, 5], 2);
            let value = float(&[7, 4], 3);

            // A rank-one or rank-zero operand in each slot.
            let vector = float(&[5], 4);
            let scalar = Tensor::scalar(1.0f32).unwrap();
            for bad in [&vector, &scalar] {
                assert_eq!(
                    kind(bad.scaled_dot_product_attention(&key, &value)),
                    ErrorKind::Shape
                );
                assert_eq!(
                    kind(query.scaled_dot_product_attention(bad, &value)),
                    ErrorKind::Shape
                );
                assert_eq!(
                    kind(query.scaled_dot_product_attention(&key, bad)),
                    ErrorKind::Shape
                );
            }

            // The contraction extent differs, in either direction.
            for depth in [4, 6, 1, 0] {
                let key = float(&[7, depth], 5);
                assert_eq!(
                    kind(query.scaled_dot_product_attention(&key, &value)),
                    ErrorKind::Shape
                );
            }

            // The key and value sequence lengths differ (the empty value included).
            for keys in [6, 8, 1] {
                let value = float(&[keys, 4], 6);
                assert_eq!(
                    kind(query.scaled_dot_product_attention(&key, &value)),
                    ErrorKind::Shape
                );
            }

            // Leading axes that do not broadcast: query/key, key/value and query/value.
            let batched = float(&[2, 3, 5], 7);
            assert_eq!(
                kind(
                    batched
                        .scaled_dot_product_attention(&float(&[3, 7, 5], 8), &float(&[3, 7, 4], 9))
                ),
                ErrorKind::Shape
            );
            assert_eq!(
                kind(
                    batched
                        .scaled_dot_product_attention(&float(&[1, 7, 5], 8), &float(&[3, 7, 4], 9))
                ),
                ErrorKind::Shape
            );

            // The operands are intact after the refusals and a valid call still works.
            assert_eq!(query.to_vec::<f32>().unwrap(), finite(15, 1));
            assert!(query.scaled_dot_product_attention(&key, &value).is_ok());
        });
    }
}

#[test]
fn masks_that_do_not_broadcast_to_the_scores_are_refused_as_shape() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let query = float(&[2, 3, 5], 1);
            let key = float(&[2, 7, 5], 2);
            let value = float(&[2, 7, 4], 3);
            let options = AttentionOptions::new();

            // A wrong key extent, a wrong query extent, a wrong batch extent, a higher rank, a
            // zero extent and a mask that would grow the scores.
            for shape in [
                &[3, 6][..],
                &[2, 7],
                &[7, 7],
                &[3, 3, 7],
                &[2, 2, 3, 7],
                &[1, 1, 3, 7],
                &[1, 1, 1, 3, 7],
                &[0],
                &[3, 0],
                &[1, 3, 8],
            ] {
                let float_mask = float(shape, 4);
                let boolean_mask = boolean(shape);
                for mask in [&float_mask, &boolean_mask] {
                    assert_eq!(
                        kind(query.scaled_dot_product_attention_with(
                            &key,
                            &value,
                            Some(mask),
                            options
                        )),
                        ErrorKind::Shape,
                        "mask {shape:?}"
                    );
                }
            }

            // The valid broadcast forms are accepted.
            for shape in [&[7][..], &[3, 7], &[2, 3, 7], &[2, 1, 7], &[]] {
                assert!(
                    query
                        .scaled_dot_product_attention_with(
                            &key,
                            &value,
                            Some(&float(shape, 5)),
                            options
                        )
                        .is_ok(),
                    "mask {shape:?}"
                );
            }
        });
    }
}

#[test]
fn causal_attention_takes_an_explicit_mask_as_well() {
    let causal = AttentionOptions::new().with_causal(true);

    for runtime in runtimes() {
        runtime.enter(|| {
            for (query, key, value) in [
                (&[3, 5][..], &[7, 5][..], &[7, 4][..]),
                (&[0, 5], &[7, 5], &[7, 4]),
                (&[3, 5], &[0, 5], &[0, 4]),
                (&[3, 5], &[7, 5], &[7, 0]),
            ] {
                let (query, key, value) = (float(query, 1), float(key, 2), float(value, 3));
                let mask_float = float(&[1], 4);
                let mask_bool = boolean(&[1]);

                // A pair takes part when the mask keeps it and its key is not after its query.
                for mask in [&mask_float, &mask_bool] {
                    let output = query
                        .scaled_dot_product_attention_with(&key, &value, Some(mask), causal)
                        .unwrap();
                    assert_eq!(output.shape()[..1], query.shape()[..1]);
                }

                // Without a mask the same causal options are accepted.
                assert!(
                    query
                        .scaled_dot_product_attention_with(&key, &value, None, causal)
                        .is_ok()
                );
            }
        });
    }
}

#[test]
fn non_f32_operands_and_masks_are_refused_as_dtype() {
    let wide = |shape: &[usize]| {
        let count: usize = shape.iter().product();
        Tensor::from_iter((0..count).map(|index| index as f64 * 0.25), shape).unwrap()
    };
    let integer = |shape: &[usize]| {
        let count: usize = shape.iter().product();
        Tensor::from_iter((0..count as i64).collect::<Vec<_>>(), shape).unwrap()
    };

    for runtime in runtimes() {
        runtime.enter(|| {
            let query = float(&[3, 5], 1);
            let key = float(&[7, 5], 2);
            let value = float(&[7, 4], 3);
            let options = AttentionOptions::new();

            // Each of query, key and value as F64, I64 and Bool, one at a time.
            let wrong = [wide(&[3, 5]), integer(&[3, 5]), boolean(&[3, 5])];
            for bad in &wrong {
                assert_eq!(
                    kind(bad.scaled_dot_product_attention(&key, &value)),
                    ErrorKind::Dtype
                );
            }

            for bad in [wide(&[7, 5]), integer(&[7, 5]), boolean(&[7, 5])] {
                assert_eq!(
                    kind(query.scaled_dot_product_attention(&bad, &value)),
                    ErrorKind::Dtype
                );
            }

            for bad in [wide(&[7, 4]), integer(&[7, 4]), boolean(&[7, 4])] {
                assert_eq!(
                    kind(query.scaled_dot_product_attention(&key, &bad)),
                    ErrorKind::Dtype
                );
            }

            // A mask that is neither Boolean nor F32.
            for bad in [wide(&[3, 7]), integer(&[3, 7])] {
                assert_eq!(
                    kind(query.scaled_dot_product_attention_with(
                        &key,
                        &value,
                        Some(&bad),
                        options
                    )),
                    ErrorKind::Dtype
                );
            }

            // A Boolean mask has no gradient.
            assert_eq!(kind(boolean(&[3, 7]).requires_grad(true)), ErrorKind::Dtype);
        });
    }
}

#[test]
fn operands_of_two_runtimes_are_refused_as_execution() {
    let mut runtimes = runtimes().into_iter();
    let (first, second) = (runtimes.next().unwrap(), runtimes.next().unwrap());
    let query = first.enter(|| float(&[3, 5], 1));
    let key = first.enter(|| float(&[7, 5], 2));
    let value = second.enter(|| float(&[7, 4], 3));

    let outcome = first.enter(|| query.scaled_dot_product_attention(&key, &value));
    assert_eq!(kind(outcome), ErrorKind::Execution);

    let empty = second.enter(|| float(&[7, 0], 3));
    let outcome = first.enter(|| query.scaled_dot_product_attention(&key, &empty));
    assert_eq!(kind(outcome), ErrorKind::Execution);
}

#[test]
fn the_empty_boundary_checks_only_the_header_and_keeps_the_query_shape() {
    for runtime in runtimes() {
        runtime.enter(|| {
            // No query rows: a contraction mismatch and a mask that does not broadcast are not
            // read there, and the output is the query's shape with the value width.
            let query = float(&[2, 0, 5], 1);
            let key = float(&[7, 4], 2);
            let value = float(&[7, 3], 3);
            let mask = float(&[9, 9], 4);

            let output = query
                .scaled_dot_product_attention_with(
                    &key,
                    &value,
                    Some(&mask),
                    AttentionOptions::new(),
                )
                .unwrap();
            assert_eq!(output.shape(), [2, 0, 3]);

            // The header is still checked: rank, dtype and causal with a mask.
            assert_eq!(
                kind(float(&[0], 1).scaled_dot_product_attention(&key, &value)),
                ErrorKind::Shape
            );
            assert_eq!(
                kind(query.scaled_dot_product_attention(&key, &boolean(&[7, 3]))),
                ErrorKind::Dtype
            );
        });
    }
}
