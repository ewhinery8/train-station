//! `logsumexp` against ATen: nonfinite and large rows, axes, keepdim, views, empty extents and
//! seeded gradients. Backward consumes the published result, including large offsets that
//! absorb the logarithmic sum, as in the pinned ATen formula.
use train_station::{ErrorKind, Tensor};

use super::{
    SEEDS, assert_tensor, backward, compare, float_tensor, gradient, gradient_rows, leaf, matrix,
    refusal, rows, runtimes,
};

#[test]
fn rows_equal_aten_including_nonfinite_and_large_magnitudes() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in rows() {
                let input = float_tensor(&values, &[values.len()]);
                let output = input.logsumexp_dim(0, false).unwrap();
                assert_tensor(&format!("logsumexp {name}"), &output, 4);
            }
        });
    }
}

#[test]
fn axes_keepdim_views_and_refusals_equal_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let view = matrix().transpose(0, 1).unwrap();
            for dim in [0isize, 1, -1, -2] {
                for (keep, suffix) in [(false, ""), (true, " keep")] {
                    let plain = matrix().logsumexp_dim(dim, keep).unwrap();
                    assert_tensor(&format!("logsumexp dim{dim}{suffix}"), &plain, 4);
                    let viewed = view.logsumexp_dim(dim, keep).unwrap();
                    assert_tensor(&format!("logsumexp view dim{dim}{suffix}"), &viewed, 4);
                    assert_eq!(plain.shape().len(), if keep { 2 } else { 1 });
                }
            }

            assert_eq!(refusal(matrix().logsumexp_dim(2, false)), ErrorKind::Index);
            assert_eq!(refusal(matrix().logsumexp_dim(-3, false)), ErrorKind::Index);
        });
    }
}

#[test]
fn rank_zero_and_empty_extents_follow_aten() {
    for runtime in runtimes() {
        runtime.enter(|| {
            let scalar = float_tensor(&[2.5], &[]);
            for dim in [0isize, -1] {
                let output = scalar.logsumexp_dim(dim, false).unwrap();
                assert!(output.shape().is_empty());
                assert_tensor(&format!("logsumexp rank0 dim{dim}"), &output, 0);
            }

            assert!(scalar.logsumexp_dim(0, true).unwrap().shape().is_empty());
            assert_tensor(
                "logsumexp rank0 keep",
                &scalar.logsumexp_dim(0, true).unwrap(),
                0,
            );

            let single = Tensor::zeros(&[0]).unwrap();
            let rows = Tensor::zeros(&[2, 0]).unwrap();
            let cols = Tensor::zeros(&[0, 3]).unwrap();
            assert_tensor(
                "logsumexp empty1",
                &single.logsumexp_dim(0, false).unwrap(),
                0,
            );
            assert_tensor(
                "logsumexp empty2 dim1",
                &rows.logsumexp_dim(1, false).unwrap(),
                0,
            );
            assert_tensor(
                "logsumexp empty3 dim0",
                &cols.logsumexp_dim(0, false).unwrap(),
                0,
            );

            for (name, tensor, dim) in [("empty2 dim0", &rows, 0), ("empty3 dim1", &cols, 1)] {
                let output = tensor.logsumexp_dim(dim, false).unwrap();
                assert_eq!(output.numel(), 0, "{name}");
                assert_tensor(&format!("logsumexp {name}"), &output, 0);
            }
        });
    }
}

#[test]
fn seeded_gradients_equal_aten_including_rounded_published_results() {
    for runtime in runtimes() {
        runtime.enter(|| {
            for (name, values) in gradient_rows() {
                let mut both = values.to_vec();
                both.extend([0.5, -1.0, 2.0, 1.0]);

                for (seed_name, seed) in SEEDS {
                    let tag = format!("{name} seed {seed_name}");
                    let input = leaf(&both, &[2, 4]);
                    backward(&input.logsumexp_dim(1, false).unwrap(), &seed[..2]);
                    check(&format!("logsumexp grad {tag}"), name, &gradient(&input));

                    let input = leaf(&both, &[2, 4]);
                    backward(&input.logsumexp_dim(1, true).unwrap(), &seed[2..]);
                    check(
                        &format!("logsumexp grad keep {tag}"),
                        name,
                        &gradient(&input),
                    );
                }
            }
        });
    }
}

/// Compare the published-result derivative with the committed ATen fixtures.
fn check(name: &str, row: &str, actual: &[f32]) {
    let scale = match row {
        "hi" => 128.0,
        "deep" => 1024.0,
        _ => 8.0,
    };
    compare(name, actual, |got, want| {
        (got - want).abs() <= f32::EPSILON * scale * want.abs().max(f32::MIN_POSITIVE)
    });
}

#[test]
fn logsumexp_axis_and_options_forms_preserve_keepdim_and_dtype_refusals() {
    let input = Tensor::from_slice(&[0.0f32; 6])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    let rows = input.logsumexp_dim(-1, true).unwrap();
    assert_eq!(rows.shape(), &[2, 1]);

    for value in rows.to_vec::<f32>().unwrap() {
        assert!((value - 3.0f32.ln()).abs() < 1e-6);
    }

    let options = train_station::ReduceOptions::new([0, 1], false);
    let full = input.logsumexp_dims(&options).unwrap();
    assert_eq!(full.shape(), &[]);
    assert!((full.to_vec::<f32>().unwrap()[0] - 6.0f32.ln()).abs() < 1e-6);

    let options = options.with_dtype(&train_station::F64_DTYPE);
    assert_eq!(refusal(input.logsumexp_dims(&options)), ErrorKind::Dtype);
}
