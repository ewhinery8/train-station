//! `conv1d` refusals by kind and late state: an invalid producer fails and a retry succeeds.
use train_station::{ConvOptions, ConvPadding, ErrorKind, Tensor, TensorError};

use super::{DEFAULT, finite, float_tensor, options, runtimes};

fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

fn zeros(shape: &[usize]) -> Tensor {
    Tensor::zeros(shape).unwrap()
}

#[test]
fn misuse_is_refused_by_shape() {
    let input = float_tensor(&finite(54, 1), &[2, 3, 9]);
    let weight = float_tensor(&finite(36, 2), &[4, 3, 3]);
    let bias = float_tensor(&finite(4, 3), &[4]);
    let shape = |input: &Tensor, weight: &Tensor, bias: Option<&Tensor>, options| {
        assert_eq!(kind(input.conv1d(weight, bias, options)), ErrorKind::Shape);
    };

    // Ranks: the input is [C, L] or [N, C, L] and the weight is [Co, C / groups, K].
    shape(&zeros(&[]), &weight, None, DEFAULT);
    shape(&zeros(&[9]), &weight, None, DEFAULT);
    shape(&zeros(&[1, 2, 3, 9]), &weight, None, DEFAULT);
    shape(&input, &zeros(&[4, 3]), None, DEFAULT);
    shape(&input, &zeros(&[4, 3, 3, 1]), None, DEFAULT);

    // Channels and groups.
    shape(&input, &zeros(&[4, 2, 3]), None, DEFAULT);
    shape(&input, &zeros(&[4, 4, 3]), None, DEFAULT);
    shape(&input, &weight, None, options(1, ConvPadding::Valid, 1, 0));
    shape(&input, &weight, None, options(1, ConvPadding::Valid, 1, 2));
    shape(
        &input,
        &zeros(&[4, 1, 3]),
        None,
        options(1, ConvPadding::Valid, 1, 3),
    );
    shape(
        &zeros(&[2, 4, 9]),
        &zeros(&[0, 2, 3]),
        None,
        options(1, ConvPadding::Valid, 1, 2),
    );

    // Stride, dilation and the same-padding rule.
    shape(&input, &weight, None, options(0, ConvPadding::Valid, 1, 1));
    shape(&input, &weight, None, options(1, ConvPadding::Valid, 0, 1));
    shape(&input, &weight, None, options(2, ConvPadding::Same, 1, 1));

    // Extents: a kernel beyond the padded input, a zero kernel, a zero length, no output channels.
    shape(&zeros(&[1, 3, 2]), &weight, None, DEFAULT);
    shape(&input, &weight, None, options(1, ConvPadding::Valid, 5, 1));
    shape(&input, &zeros(&[4, 3, 0]), None, DEFAULT);
    shape(&zeros(&[2, 3, 0]), &weight, None, DEFAULT);
    shape(
        &zeros(&[2, 3, 0]),
        &weight,
        None,
        options(1, ConvPadding::Zeros([2]), 1, 1),
    );
    shape(&zeros(&[0, 3, 0]), &weight, None, DEFAULT);
    shape(&zeros(&[2, 0, 0]), &zeros(&[4, 0, 3]), None, DEFAULT);
    shape(&input, &zeros(&[0, 3, 3]), None, DEFAULT);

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

    // Overflowing extents are refused rather than wrapped.
    shape(
        &input,
        &weight,
        None,
        options(1, ConvPadding::Valid, usize::MAX, 1),
    );
    shape(
        &input,
        &weight,
        None,
        options(1, ConvPadding::Zeros([usize::MAX]), 1, 1),
    );
    shape(
        &input,
        &weight,
        None,
        options(1, ConvPadding::Zeros([usize::MAX / 2 + 1]), 1, 1),
    );

    // A refused call leaves the operands usable: a valid call still succeeds.
    assert_eq!(
        input.conv1d(&weight, Some(&bias), DEFAULT).unwrap().shape(),
        &[2, 4, 7]
    );
}

#[test]
fn a_stride_beyond_the_input_publishes_one_output_and_a_padding_beyond_the_kernel_is_accepted() {
    let input = float_tensor(&finite(9, 6), &[1, 1, 9]);
    let weight = float_tensor(&finite(3, 7), &[1, 1, 3]);

    let strided = input
        .conv1d(&weight, None, options(usize::MAX, ConvPadding::Valid, 1, 1))
        .unwrap();
    assert_eq!(strided.shape(), &[1, 1, 1]);

    let padded = input
        .conv1d(&weight, None, options(1, ConvPadding::Zeros([20]), 1, 1))
        .unwrap();
    assert_eq!(padded.shape(), &[1, 1, 47]);
}

#[test]
fn unsupported_or_mismatched_operands_are_refused_by_dtype() {
    let input = float_tensor(&finite(54, 1), &[2, 3, 9]);
    let weight = float_tensor(&finite(36, 2), &[4, 3, 3]);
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

    dtype(integers(54, &[2, 3, 9]).conv1d(&weight, None, DEFAULT));
    dtype(input.conv1d(&integers(36, &[4, 3, 3]), None, DEFAULT));
    dtype(input.conv1d(&weight, Some(&integers(4, &[4])), DEFAULT));
    dtype(doubles(54, &[2, 3, 9]).conv1d(&weight, None, DEFAULT));
    dtype(input.conv1d(&doubles(36, &[4, 3, 3]), None, DEFAULT));
    dtype(input.conv1d(&weight, Some(&doubles(4, &[4])), DEFAULT));
    dtype(integers(54, &[2, 3, 9]).conv1d(&weight, Some(&bias), DEFAULT));
}

#[test]
fn an_invalid_producer_fails_and_the_inputs_survive_for_a_retry() {
    let options: ConvOptions<1> = DEFAULT;
    for runtime in runtimes("conv1d") {
        runtime.enter(|| {
            let source = float_tensor(&[1.0, 2.0, 3.0, 4.0], &[4]);
            let bad_index = Tensor::from_slice(&[9i64, 9, 9, 9]).unwrap();
            let good_index = Tensor::from_slice(&[3i64, 2, 1, 0]).unwrap();
            let taps = float_tensor(&[1.0, 1.0], &[1, 1, 2]);
            let bias = float_tensor(&[0.25], &[1]);

            // The bad producer feeds the input, the weight and the bias in turn.
            for operand in 0..3 {
                let bad = source.gather(0, &bad_index).unwrap();
                let outcome = match operand {
                    0 => bad
                        .reshape(&[1, 1, 4])
                        .unwrap()
                        .conv1d(&taps, Some(&bias), options),
                    1 => float_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).conv1d(
                        &bad.slice(0, train_station::SliceRange::new(0, 2))
                            .unwrap()
                            .reshape(&[1, 1, 2])
                            .unwrap(),
                        Some(&bias),
                        options,
                    ),
                    _ => float_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4]).conv1d(
                        &taps,
                        Some(&bad.slice(0, train_station::SliceRange::new(0, 1)).unwrap()),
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
                .reshape(&[1, 1, 4])
                .unwrap();
            let output = good.conv1d(&taps, Some(&bias), options).unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), vec![7.25, 5.25, 3.25]);
            assert_eq!(source.to_vec::<f32>().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        });
    }
}

#[test]
fn unavailable_forced_teams_are_refused_for_forward_and_adjoint() {
    for prefix in ["conv1d", "conv1d_adjoint"] {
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
                            .conv1d(&weight, bias.as_ref(), problem.options)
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
