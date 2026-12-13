use train_station::{BackwardOptions, C128, F32_DTYPE, ReduceOptions, Tensor};

use super::shape_classes::{
    assert_values, axes, differentiable, dtypes, groups, seed, shape_classes,
};

#[test]
fn all_supported_dtypes_average_shape_classes_and_nonuniform_seeds() {
    for dtype in dtypes() {
        for class in shape_classes(dtype) {
            for dims in axes(class.input.shape()) {
                let (slots, count, extent) = groups(class.input.shape(), &dims);
                let mut expected = vec![C128::new(0.0, 0.0); count];
                for (&slot, &source) in slots.iter().zip(&class.source) {
                    expected[slot] += class.values[source];
                }

                for total in &mut expected {
                    *total = if extent == 0 {
                        C128::new(f64::NAN, if dtype.caps().complex { f64::NAN } else { 0.0 })
                    } else {
                        *total / C128::new(extent as f64, 0.0)
                    };
                }

                for keepdim in [false, true] {
                    let output = class
                        .input
                        .mean_dims(&ReduceOptions::new(dims.clone(), keepdim))
                        .unwrap();
                    let (shape, _) = super::plan(class.input.shape(), &dims, keepdim);

                    assert_eq!(output.shape(), shape);
                    assert_eq!(
                        output.dtype(),
                        if differentiable(dtype) {
                            dtype
                        } else {
                            &F32_DTYPE
                        }
                    );
                    assert_values(&output, &expected);

                    if differentiable(dtype) {
                        let (cotangent, seeds) = seed(&output);
                        let mut gradient = vec![C128::new(0.0, 0.0); class.values.len()];
                        for (&slot, &source) in slots.iter().zip(&class.source) {
                            gradient[source] += seeds[slot] / C128::new(extent as f64, 0.0);
                        }

                        output
                            .backward_with(
                                BackwardOptions::new()
                                    .with_seed(cotangent)
                                    .with_retain(true),
                            )
                            .unwrap();

                        let actual = class.leaf.grad().unwrap();
                        assert_eq!(actual.shape(), class.leaf.shape());
                        assert_eq!(actual.dtype(), dtype);
                        assert_values(&actual, &gradient);
                        class.leaf.zero_grad().unwrap();
                    } else {
                        assert!(!output.tracks_grad());
                    }
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_mean_checks_zero_before_overflowing_extents() {
    let shape = [1usize << 32, 1usize << 32, 0];
    for dtype in dtypes() {
        for dims in [vec![], vec![0, 1]] {
            let input = Tensor::zeros(&shape)
                .unwrap()
                .cast(dtype)
                .unwrap()
                .requires_grad(differentiable(dtype))
                .unwrap();

            let output = input
                .mean_dims(&ReduceOptions::new(dims.clone(), false))
                .unwrap();

            assert_eq!(
                output.shape(),
                if dims.is_empty() { &[][..] } else { &[0][..] }
            );
            assert!(
                super::shape_classes::read(&output)
                    .iter()
                    .all(|value| value.re.is_nan())
            );

            if differentiable(dtype) {
                let (cotangent, _) = seed(&output);
                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(cotangent)
                            .with_retain(false),
                    )
                    .unwrap();

                let gradient = input.grad().unwrap();
                assert_eq!(gradient.shape(), shape);
                assert_eq!(gradient.numel(), 0);
            }
        }
    }
}

#[test]
fn every_dtype_checks_axes_before_running_mean() {
    for dtype in dtypes() {
        super::shape_classes::assert_axis_errors(dtype, |input, dims| {
            input.mean_dims(&ReduceOptions::new(dims.to_vec(), false))
        });
    }
}
