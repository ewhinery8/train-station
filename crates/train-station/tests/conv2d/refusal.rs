//! `conv2d` refusals by kind and late state: an invalid producer fails and a retry succeeds.
use train_station::{ConvOptions, ConvPadding, ErrorKind, SliceRange, Tensor, TensorError};

use super::{DEFAULT, finite, float_tensor, options, runtimes};

fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

fn zeros(shape: &[usize]) -> Tensor {
    Tensor::zeros(shape).unwrap()
}

#[test]
fn misuse_is_refused_by_shape() {
    let input = float_tensor(&finite(2 * 3 * 6 * 7, 1), &[2, 3, 6, 7]);
    let weight = float_tensor(&finite(4 * 3 * 3 * 3, 2), &[4, 3, 3, 3]);
    let bias = float_tensor(&finite(4, 3), &[4]);
    let shape = |input: &Tensor, weight: &Tensor, bias: Option<&Tensor>, options| {
        assert_eq!(kind(input.conv2d(weight, bias, options)), ErrorKind::Shape);
    };
    let valid = |stride, dilation, groups| options(stride, ConvPadding::Valid, dilation, groups);

    // Ranks: the input is [C, H, W] or [N, C, H, W] and the weight is [Co, C / groups, Kh, Kw].
    shape(&zeros(&[]), &weight, None, DEFAULT);
    shape(&zeros(&[9]), &weight, None, DEFAULT);
    shape(&zeros(&[3, 9]), &weight, None, DEFAULT);
    shape(&zeros(&[1, 1, 2, 3, 9]), &weight, None, DEFAULT);
    shape(&input, &zeros(&[4, 3, 3]), None, DEFAULT);
    shape(&input, &zeros(&[4, 3, 3, 3, 1]), None, DEFAULT);

    // Channels and groups.
    shape(&input, &zeros(&[4, 2, 3, 3]), None, DEFAULT);
    shape(&input, &zeros(&[4, 4, 3, 3]), None, DEFAULT);
    shape(&input, &weight, None, valid([1, 1], [1, 1], 0));
    shape(&input, &weight, None, valid([1, 1], [1, 1], 2));
    shape(
        &input,
        &zeros(&[4, 1, 3, 3]),
        None,
        valid([1, 1], [1, 1], 3),
    );
    shape(
        &zeros(&[2, 4, 6, 7]),
        &zeros(&[0, 2, 3, 3]),
        None,
        valid([1, 1], [1, 1], 2),
    );

    // Stride, dilation and the same-padding rule, on either axis.
    shape(&input, &weight, None, valid([0, 1], [1, 1], 1));
    shape(&input, &weight, None, valid([1, 0], [1, 1], 1));
    shape(&input, &weight, None, valid([1, 1], [0, 1], 1));
    shape(&input, &weight, None, valid([1, 1], [1, 0], 1));
    shape(
        &input,
        &weight,
        None,
        options([2, 1], ConvPadding::Same, [1, 1], 1),
    );
    shape(
        &input,
        &weight,
        None,
        options([1, 2], ConvPadding::Same, [1, 1], 1),
    );

    // Extents: a kernel beyond the padded input on one axis or both, a zero kernel or length on
    // one axis, no output channels.
    shape(&zeros(&[1, 3, 2, 2]), &weight, None, DEFAULT);
    shape(&zeros(&[1, 3, 6, 2]), &weight, None, DEFAULT);
    shape(&zeros(&[1, 3, 2, 7]), &weight, None, DEFAULT);
    shape(&input, &weight, None, valid([1, 1], [1, 5], 1));
    shape(&input, &weight, None, valid([1, 1], [5, 1], 1));
    shape(&input, &zeros(&[4, 3, 0, 3]), None, DEFAULT);
    shape(&input, &zeros(&[4, 3, 3, 0]), None, DEFAULT);
    shape(&zeros(&[2, 3, 0, 7]), &weight, None, DEFAULT);
    shape(&zeros(&[2, 3, 6, 0]), &weight, None, DEFAULT);
    shape(&input, &zeros(&[0, 3, 3, 3]), None, DEFAULT);

    // Bias: a vector of the output channels and nothing else.
    shape(
        &input,
        &weight,
        Some(&float_tensor(&finite(5, 4), &[5])),
        DEFAULT,
    );
    shape(
        &input,
        &weight,
        Some(&Tensor::scalar(1.0f32).unwrap()),
        DEFAULT,
    );
    shape(
        &input,
        &weight,
        Some(&float_tensor(&finite(4, 5), &[1, 4])),
        DEFAULT,
    );
    shape(&input, &weight, Some(&zeros(&[0])), DEFAULT);
    shape(&input, &weight, Some(&float_tensor(&[1.0], &[1])), DEFAULT);

    // Overflowing extents are refused rather than wrapped, on either axis.
    for axis in 0..2 {
        let mut dilation = [1, 1];
        dilation[axis] = usize::MAX;
        shape(&input, &weight, None, valid([1, 1], dilation, 1));
        for pad in [usize::MAX, usize::MAX / 2 + 1] {
            let mut padding = [0, 0];
            padding[axis] = pad;
            shape(
                &input,
                &weight,
                None,
                options([1, 1], ConvPadding::Zeros(padding), [1, 1], 1),
            );
        }
    }

    // A refused call leaves the operands usable: a valid call still succeeds.
    assert_eq!(
        input.conv2d(&weight, Some(&bias), DEFAULT).unwrap().shape(),
        &[2, 4, 4, 5]
    );
}

#[test]
fn a_stride_beyond_the_input_publishes_one_output_and_a_padding_beyond_the_kernel_is_accepted() {
    let input = float_tensor(&finite(30, 6), &[1, 1, 5, 6]);
    let weight = float_tensor(&finite(9, 7), &[1, 1, 3, 3]);

    let strided = input
        .conv2d(
            &weight,
            None,
            options([usize::MAX, usize::MAX], ConvPadding::Valid, [1, 1], 1),
        )
        .unwrap();
    assert_eq!(strided.shape(), &[1, 1, 1, 1]);

    // One axis beyond the input, the other not.
    let mixed = input
        .conv2d(
            &weight,
            None,
            options([usize::MAX, 1], ConvPadding::Valid, [1, 1], 1),
        )
        .unwrap();
    assert_eq!(mixed.shape(), &[1, 1, 1, 4]);

    let padded = input
        .conv2d(
            &weight,
            None,
            options([1, 1], ConvPadding::Zeros([20, 7]), [1, 1], 1),
        )
        .unwrap();
    assert_eq!(padded.shape(), &[1, 1, 43, 18]);
}

#[test]
fn unsupported_or_mismatched_operands_are_refused_by_dtype() {
    let input = float_tensor(&finite(2 * 3 * 6 * 7, 1), &[2, 3, 6, 7]);
    let weight = float_tensor(&finite(4 * 3 * 3 * 3, 2), &[4, 3, 3, 3]);
    let bias = float_tensor(&finite(4, 3), &[4]);
    let integers = |count: usize, shape: &[usize]| {
        Tensor::from_slice(&(0..count as i64).collect::<Vec<_>>())
            .unwrap()
            .reshape(shape)
            .unwrap()
    };
    let doubles = |count: usize, shape: &[usize]| {
        Tensor::from_slice(&(0..count).map(|value| value as f64).collect::<Vec<_>>())
            .unwrap()
            .reshape(shape)
            .unwrap()
    };
    let dtype = |result| assert_eq!(kind(result), ErrorKind::Dtype);

    dtype(integers(252, &[2, 3, 6, 7]).conv2d(&weight, None, DEFAULT));
    dtype(input.conv2d(&integers(108, &[4, 3, 3, 3]), None, DEFAULT));
    dtype(input.conv2d(&weight, Some(&integers(4, &[4])), DEFAULT));
    dtype(doubles(252, &[2, 3, 6, 7]).conv2d(&weight, None, DEFAULT));
    dtype(input.conv2d(&doubles(108, &[4, 3, 3, 3]), None, DEFAULT));
    dtype(input.conv2d(&weight, Some(&doubles(4, &[4])), DEFAULT));
    dtype(integers(252, &[2, 3, 6, 7]).conv2d(&weight, Some(&bias), DEFAULT));
}

#[test]
fn an_invalid_producer_fails_and_the_inputs_survive_for_a_retry() {
    let options: ConvOptions<2> = DEFAULT;
    for runtime in runtimes("conv2d") {
        runtime.enter(|| {
            let source = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let bad_index = Tensor::from_slice(&[9i64, 9, 9, 9]).unwrap();
            let good_index = Tensor::from_slice(&[3i64, 2, 1, 0]).unwrap();
            let taps = float_tensor(&[1.0, 1.0], &[1, 1, 1, 2]);
            let bias = float_tensor(&[0.25], &[1]);
            let plane = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);

            // The bad producer feeds the input, the weight and the bias in turn.
            for operand in 0..3 {
                let bad = source.gather(0, &bad_index).unwrap();
                let outcome = match operand {
                    0 => bad
                        .reshape(&[1, 1, 2, 2])
                        .unwrap()
                        .conv2d(&taps, Some(&bias), options),
                    1 => plane.conv2d(
                        &bad.slice(0, SliceRange::new(0, 2))
                            .unwrap()
                            .reshape(&[1, 1, 1, 2])
                            .unwrap(),
                        Some(&bias),
                        options,
                    ),
                    _ => plane.conv2d(
                        &taps,
                        Some(&bad.slice(0, SliceRange::new(0, 1)).unwrap()),
                        options,
                    ),
                }
                .and_then(|output| output.to_vec::<f32>().map(|_| ()));
                assert_eq!(
                    outcome.unwrap_err().kind(),
                    ErrorKind::Index,
                    "operand {operand}"
                );
            }

            let good = source
                .gather(0, &good_index)
                .unwrap()
                .reshape(&[1, 1, 2, 2])
                .unwrap();
            let output = good.conv2d(&taps, Some(&bias), options).unwrap();
            assert_eq!(output.shape(), &[1, 1, 2, 1]);
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![7.25, 3.25]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        });
    }
}

#[test]
fn unavailable_forced_teams_are_refused_for_forward_and_adjoint() {
    for prefix in ["conv2d", "conv2d_adjoint"] {
        for kernel in super::forced_kernels(prefix, train_station::runtime::CpuFeatures::detect()) {
            let isa = kernel.strip_prefix(&format!("{prefix}_cpu_")).unwrap();
            for limit in [1, 4] {
                if limit > 1 && cfg!(feature = "parallel") {
                    continue;
                }
                for workers in [2, 4] {
                    let schedule = format!("conv-team{workers}-{isa}");
                    let runtime = super::runtime_with(
                        train_station::kernel::DispatchMode::force_schedule(
                            (&kernel, "1.0.0"),
                            (&schedule, workers),
                        ),
                        limit,
                    );
                    runtime.enter(|| {
                        let problem = super::form_problem(&super::FORMS[1], 7);
                        let (input, weight, bias) = problem.tensors();
                        let input = input.requires_grad(true).unwrap();
                        let weight = weight.requires_grad(true).unwrap();

                        let result = input
                            .conv2d(&weight, bias.as_ref(), problem.options)
                            .and_then(|output| {
                                if prefix.ends_with("_adjoint") {
                                    output.backward_with(
                                        train_station::BackwardOptions::new()
                                            .with_seed(Tensor::ones(output.shape()).unwrap()),
                                    )
                                } else {
                                    output.to_vec::<f32>().map(|_| ())
                                }
                            });

                        assert_eq!(result.unwrap_err().kind(), ErrorKind::Catalog);
                        assert!(input.grad().is_none());
                        assert!(weight.grad().is_none());
                        assert!(
                            runtime
                                .selected_paths()
                                .iter()
                                .all(|path| path.name != kernel)
                        );
                    });
                }
            }
        }
    }
}
