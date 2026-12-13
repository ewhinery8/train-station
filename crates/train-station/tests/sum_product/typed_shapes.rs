use train_station::{BackwardOptions, C128, I64_DTYPE, ReduceOptions, Tensor};

use super::shape_classes::{
    Class, assert_values, axes, differentiable, dtypes, groups, seed, shape_classes,
};

fn check(class: &Class, options: &ReduceOptions, product: bool) {
    let (slots, count, _) = groups(class.input.shape(), options.dims());
    let identity = C128::new(f64::from(product), 0.0);
    let mut expected = vec![identity; count];
    let mut nonzero_products = vec![C128::new(1.0, 0.0); count];
    let mut zeros = vec![0; count];

    for (&slot, &source) in slots.iter().zip(&class.source) {
        let value = class.values[source];
        expected[slot] = if product {
            expected[slot] * value
        } else {
            expected[slot] + value
        };

        if value == C128::new(0.0, 0.0) {
            zeros[slot] += 1;
        } else {
            nonzero_products[slot] *= value;
        }
    }

    let output = if product {
        class.input.product_dims(options)
    } else {
        class.input.sum_dims(options)
    }
    .unwrap();
    let (shape, _) = super::plan(class.input.shape(), options.dims(), options.keepdim);
    assert_eq!(output.shape(), shape);

    let dtype = class.input.dtype();
    let expected_dtype = if differentiable(dtype) || dtype.width() == 16 {
        dtype
    } else {
        &I64_DTYPE
    };
    assert_eq!(output.dtype(), expected_dtype);
    assert_values(&output, &expected);

    if !product && options.dims().is_empty() && !options.keepdim {
        assert_values(&class.input.sum().unwrap(), &expected);
    }

    if !differentiable(dtype) {
        assert!(!output.tracks_grad());
        return;
    }

    let (cotangent, seeds) = seed(&output);
    let mut gradient = vec![C128::new(0.0, 0.0); class.values.len()];

    for (&slot, &source) in slots.iter().zip(&class.source) {
        let derivative = if !product {
            C128::new(1.0, 0.0)
        } else {
            match (zeros[slot], class.values[source] == C128::new(0.0, 0.0)) {
                (0, _) => nonzero_products[slot] / class.values[source],
                (1, true) => nonzero_products[slot],
                _ => C128::new(0.0, 0.0),
            }
        };
        gradient[source] += seeds[slot] * derivative.conj();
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

#[test]
fn all_supported_dtypes_reduce_shape_classes_and_nonuniform_seeds() {
    for dtype in dtypes() {
        for product in [false, true] {
            for class in shape_classes(dtype) {
                for dims in axes(class.input.shape()) {
                    for keepdim in [false, true] {
                        check(&class, &ReduceOptions::new(dims.clone(), keepdim), product);
                    }
                }
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_shape_classes_do_not_multiply_unaddressed_extents() {
    let shape = [1usize << 32, 1usize << 32, 0];
    for dtype in dtypes() {
        for product in [false, true] {
            for dims in [vec![], vec![0, 1]] {
                let input = Tensor::zeros(&shape)
                    .unwrap()
                    .cast(dtype)
                    .unwrap()
                    .requires_grad(differentiable(dtype))
                    .unwrap();
                let options = ReduceOptions::new(dims.clone(), false);
                let output = if product {
                    input.product_dims(&options)
                } else {
                    input.sum_dims(&options)
                }
                .unwrap();

                assert_eq!(
                    output.shape(),
                    if dims.is_empty() { &[][..] } else { &[0][..] }
                );
                let expected = vec![C128::new(f64::from(product), 0.0); output.numel()];
                assert_values(&output, &expected);

                if differentiable(dtype) {
                    let (cotangent, _) = seed(&output);
                    output
                        .backward_with(
                            BackwardOptions::new()
                                .with_seed(cotangent)
                                .with_retain(true),
                        )
                        .unwrap();

                    let gradient = input.grad().unwrap();
                    assert_eq!(gradient.shape(), shape);
                    assert_eq!(gradient.numel(), 0);
                }
            }
        }
    }
}

#[test]
fn every_dtype_checks_axes_before_running_a_reduction() {
    for dtype in dtypes() {
        for product in [false, true] {
            super::shape_classes::assert_axis_errors(dtype, |input, dims| {
                let options = ReduceOptions::new(dims.to_vec(), false);
                if product {
                    input.product_dims(&options)
                } else {
                    input.sum_dims(&options)
                }
            });
        }
    }
}
