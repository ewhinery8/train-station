use train_station::{BackwardOptions, C128, F32_DTYPE, F64_DTYPE, Tensor, VarOptions};

use super::shape_classes::{
    assert_values, axes, differentiable, dtypes, groups, seed, shape_classes,
};

#[test]
fn real_and_complex_moments_cover_shape_classes_and_nonuniform_seeds() {
    for dtype in dtypes().into_iter().filter(|dtype| differentiable(dtype)) {
        for class in shape_classes(dtype) {
            for dims in axes(class.input.shape()) {
                let (slots, count, extent) = groups(class.input.shape(), &dims);
                let mut means = vec![C128::new(0.0, 0.0); count];

                for (&slot, &source) in slots.iter().zip(&class.source) {
                    means[slot] += class.values[source];
                }

                for mean in &mut means {
                    *mean /= C128::new(extent as f64, 0.0);
                }

                for correction in [0, 1, 2, 5] {
                    let divisor = extent.saturating_sub(correction) as f64;
                    let mut variance = vec![0.0; count];

                    for (&slot, &source) in slots.iter().zip(&class.source) {
                        let delta = class.values[source] - means[slot];
                        variance[slot] += delta.re * delta.re + delta.im * delta.im;
                    }

                    for value in &mut variance {
                        *value /= divisor;
                    }

                    for square_root in [false, true] {
                        for keepdim in [false, true] {
                            let options = VarOptions::new(dims.clone(), keepdim, correction);
                            let output = if square_root {
                                class.input.std_dims(&options)
                            } else {
                                class.input.var_dims(&options)
                            }
                            .unwrap();

                            let (shape, _) = super::plan(class.input.shape(), &dims, keepdim);
                            assert_eq!(output.shape(), shape);

                            let real_dtype = match dtype.identity().name {
                                "c64" => &F32_DTYPE,
                                "c128" => &F64_DTYPE,
                                _ => dtype,
                            };
                            assert_eq!(output.dtype(), real_dtype);

                            let expected: Vec<C128> = variance
                                .iter()
                                .map(|&value| {
                                    C128::new(if square_root { value.sqrt() } else { value }, 0.0)
                                })
                                .collect();
                            assert_values(&output, &expected);

                            // Singular correction boundaries have separate IEEE tests; smooth
                            // rows here exercise the seeded adjoint of the shape and view maps.
                            if extent == 0 || extent > correction {
                                let (cotangent, seeds) = seed(&output);
                                let mut gradient = vec![C128::new(0.0, 0.0); class.values.len()];

                                for (&slot, &source) in slots.iter().zip(&class.source) {
                                    let scale = if square_root {
                                        if variance[slot] == 0.0 {
                                            0.0
                                        } else {
                                            seeds[slot].re / (divisor * variance[slot].sqrt())
                                        }
                                    } else {
                                        2.0 * seeds[slot].re / divisor
                                    };
                                    gradient[source] += (class.values[source] - means[slot])
                                        * C128::new(scale, 0.0);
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
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_moments_do_not_compute_unaddressed_products() {
    let shape = [1usize << 32, 1usize << 32, 0];
    for dtype in dtypes().into_iter().filter(|dtype| differentiable(dtype)) {
        for dims in [vec![], vec![0, 1]] {
            for square_root in [false, true] {
                let input = Tensor::zeros(&shape)
                    .unwrap()
                    .cast(dtype)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let options = VarOptions::new(dims.clone(), false, 0);
                let output = if square_root {
                    input.std_dims(&options)
                } else {
                    input.var_dims(&options)
                }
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
fn every_moment_dtype_checks_axes_before_running() {
    for dtype in dtypes().into_iter().filter(|dtype| differentiable(dtype)) {
        for square_root in [false, true] {
            super::shape_classes::assert_axis_errors(dtype, |input, dims| {
                let options = VarOptions::new(dims.to_vec(), false, 0);
                if square_root {
                    input.std_dims(&options)
                } else {
                    input.var_dims(&options)
                }
            });
        }
    }
}
