//! Operand storage and lifetimes: transposed, offset and expanded operands read in logical order,
//! an invalid producer fails and a retry succeeds, and the output is fresh storage.
use train_station::{ErrorKind, SliceRange, Tensor};

use super::{
    Call, assert_call, assert_outputs, finite, float_tensor, runtimes, runtimes_by_kernel,
};

/// The expected elements of one call over logical values.
fn expected(call: &Call) -> Vec<super::Expected> {
    call.expected()
}

#[test]
fn transposed_offset_expanded_and_selected_operands_read_in_logical_order() {
    let stored = finite(60, 5);
    for (kernel, runtime) in runtimes_by_kernel() {
        // A forced packed kernel is ineligible for a non-contiguous operand and the call is
        // refused; the scalar kernel and the automatic choice read the logical order.
        let packed = kernel.is_some_and(|name| name != "layer_norm_cpu_scalar");
        let strided = |result: Result<Tensor, train_station::TensorError>,
                       shape: &[usize],
                       call: &Call,
                       label: &str| {
            if packed {
                let refused = result.and_then(|output| output.to_vec::<f32>().map(|_| ()));
                assert_eq!(refused.expect_err(label).kind(), ErrorKind::Catalog);
            } else {
                assert_outputs(label, &result.unwrap(), (shape, &expected(call)));
            }
        };

        runtime.enter(|| {
            // An input stored [W, R] and transposed to [R, W], with a weight selected from the
            // even columns of a [W, 2] store and a bias sliced at a byte offset.
            let input = float_tensor(&stored[..21], &[7, 3])
                .transpose(0, 1)
                .unwrap();
            let logical: Vec<f32> = (0..21)
                .map(|flat| stored[(flat % 7) * 3 + flat / 7])
                .collect();
            let wide = float_tensor(&stored[20..34], &[7, 2]);
            let weight = wide.select(1, 0).unwrap();
            let long = float_tensor(&stored[40..50], &[10]);
            let bias = long.slice(0, SliceRange::new(2, 9)).unwrap();
            let call = Call {
                input: (vec![3, 7], logical),
                shape: vec![7],
                weight: Some((0..7).map(|row| stored[20 + row * 2]).collect()),
                bias: Some(stored[42..49].to_vec()),
                epsilon: None,
            };

            let output = input.layer_norm(&[7], Some(&weight), Some(&bias));
            strided(output.clone(), &[3, 7], &call, "strided");

            // The strided call equals the packed call bit for bit.
            let reference = float_tensor(&call.input.1, &[3, 7])
                .layer_norm(
                    &[7],
                    Some(&float_tensor(call.weight.as_ref().unwrap(), &[7])),
                    Some(&float_tensor(call.bias.as_ref().unwrap(), &[7])),
                )
                .unwrap();

            if let (false, Ok(output)) = (packed, output) {
                assert_eq!(super::bits(&output), super::bits(&reference));
            }

            // A stride-zero expanded input row, weight and bias, and an offset slice of rows.
            let row = float_tensor(&stored[..5], &[1, 5]).expand(&[4, 5]).unwrap();
            let gain = float_tensor(&stored[5..6], &[1]).expand(&[5]).unwrap();
            let shift = float_tensor(&stored[6..7], &[1]).expand(&[5]).unwrap();

            let call = Call {
                input: (vec![4, 5], (0..20).map(|flat| stored[flat % 5]).collect()),
                shape: vec![5],
                weight: Some(vec![stored[5]; 5]),
                bias: Some(vec![stored[6]; 5]),
                epsilon: Some(1e-3),
            };

            let output = row.layer_norm_eps(&[5], Some(&gain), Some(&shift), 1e-3);
            strided(output, &[4, 5], &call, "expanded");

            let rows = float_tensor(&stored[..40], &[8, 5])
                .slice(0, SliceRange::new(3, 7))
                .unwrap();

            let call = Call {
                input: (vec![4, 5], stored[15..35].to_vec()),
                shape: vec![5],
                weight: None,
                bias: None,
                epsilon: None,
            };

            // A contiguous slice at a byte offset is eligible for every kernel.
            let output = rows.layer_norm(&[5], None, None).unwrap();
            assert_outputs("offset rows", &output, (&[4, 5], &expected(&call)));

            // A permuted rank-3 input normalized over its last two axes.
            let cube = float_tensor(&stored[..24], &[4, 3, 2])
                .permute(&[1, 2, 0])
                .unwrap();

            let logical: Vec<f32> = (0..24)
                .map(|flat| {
                    let (outer, middle, inner) = (flat / 8, (flat / 4) % 2, flat % 4);
                    stored[inner * 6 + outer * 2 + middle]
                })
                .collect();

            let call = Call {
                input: (vec![3, 2, 4], logical),
                shape: vec![2, 4],
                weight: None,
                bias: None,
                epsilon: None,
            };

            strided(
                cube.layer_norm(&[2, 4], None, None),
                &[3, 2, 4],
                &call,
                "permuted",
            );
        });
    }
}

#[test]
fn the_output_is_fresh_storage_and_the_operands_are_unchanged() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let call = Call::form(&(&[3, 4], &[4], 3), 1);
            let input = float_tensor(&call.input.1, &[3, 4]);
            let weight = float_tensor(call.weight.as_ref().unwrap(), &[4]);
            let bias = float_tensor(call.bias.as_ref().unwrap(), &[4]);
            let first = input.layer_norm(&[4], Some(&weight), Some(&bias)).unwrap();
            let before = super::bits(&first);

            // A second call and an overwrite-free read leave both results and operands intact.
            let second = input.layer_norm(&[4], Some(&weight), Some(&bias)).unwrap();

            assert_eq!(super::bits(&second), before);
            assert_eq!(input.to_vec::<f32>().unwrap(), call.input.1);
            assert_eq!(
                weight.to_vec::<f32>().unwrap(),
                *call.weight.as_ref().unwrap()
            );
            assert_eq!(bias.to_vec::<f32>().unwrap(), *call.bias.as_ref().unwrap());
            assert_call("repeat", &call);
        });
    }
}

#[test]
fn an_invalid_producer_fails_on_any_operand_and_a_retry_succeeds() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let source = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let bad_index = Tensor::from_slice(&[0i64, 1, 2, 9]).unwrap();
            let good_index = Tensor::from_slice(&[3i64, 2, 1, 0]).unwrap();
            let rows = float_tensor(&[1.0, 2.0, 4.0, 8.0, 0.0, 1.0, 0.0, 1.0], &[2, 4]);
            let gain = float_tensor(&[1.0, 0.5, 2.0, 1.0], &[4]);
            let shift = float_tensor(&[0.0, 0.25, 0.5, 0.0], &[4]);
            let bad = source.gather(0, &bad_index).unwrap();

            for operand in 0..3 {
                let outcome = match operand {
                    0 => bad
                        .unsqueeze(0)
                        .unwrap()
                        .expand(&[2, 4])
                        .unwrap()
                        .layer_norm(&[4], Some(&gain), Some(&shift)),
                    1 => rows.layer_norm(&[4], Some(&bad), Some(&shift)),
                    _ => rows.layer_norm(&[4], Some(&gain), Some(&bad)),
                }
                .and_then(|output| output.to_vec::<f32>().map(|_| ()));
                assert_eq!(
                    outcome.unwrap_err().kind(),
                    ErrorKind::Index,
                    "operand {operand}"
                );
            }

            let good = source.gather(0, &good_index).unwrap();
            let output = rows.layer_norm(&[4], Some(&good), Some(&shift)).unwrap();

            let call = Call {
                input: (vec![2, 4], rows.to_vec::<f32>().unwrap()),
                shape: vec![4],
                weight: Some(vec![4.0, 3.0, 2.0, 1.0]),
                bias: Some(vec![0.0, 0.25, 0.5, 0.0]),
                epsilon: None,
            };

            assert_outputs("retry", &output, (&[2, 4], &expected(&call)));
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        });
    }
}
