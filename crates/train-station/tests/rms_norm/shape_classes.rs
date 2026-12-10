//! Typed shape and expanded-leaf VJPs against the same rows in the established dense form.
use train_station::{
    BF16_DTYPE, BackwardOptions, C64_DTYPE, C128, C128_DTYPE, Dtype, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, Tensor,
};

fn make(count: usize, shape: &[usize], dtype: &Dtype) -> Tensor {
    let complex =
        dtype.identity() == C128_DTYPE.identity() || dtype.identity() == C64_DTYPE.identity();
    Tensor::from_iter(
        (0..count).map(|index| {
            C128::new(
                0.5 + (index % 4) as f64 * 0.25,
                if complex {
                    ((index % 4) % 3) as f64 * 0.125
                } else {
                    0.0
                },
            )
        }),
        shape,
    )
    .unwrap()
    .cast(dtype)
    .unwrap()
}

fn values(tensor: &Tensor) -> Vec<C128> {
    tensor.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap()
}

fn compare(actual: &Tensor, expected: &[C128]) {
    let tolerance = match actual.dtype().name() {
        "f64" | "c128" => 1e-12,
        "f16" | "bf16" => 0.02,
        _ => 2e-5,
    };

    let actual = values(actual);
    assert_eq!(actual.len(), expected.len());

    for (actual, expected) in actual.iter().zip(expected) {
        for (actual, expected) in [(actual.re, expected.re), (actual.im, expected.im)] {
            assert!(
                (actual - expected).abs() <= tolerance * (1.0 + expected.abs()),
                "{actual} != {expected}"
            );
        }
    }
}

fn normalize(input: &Tensor, weight: &Tensor) -> Tensor {
    let width = *input.shape().last().unwrap();
    input.rms_norm_eps(&[width], Some(weight), 0.25).unwrap()
}

fn check(shape: &[usize], dtype: &Dtype, expanded: bool) {
    let width = *shape.last().unwrap();
    let count: usize = shape.iter().product();
    let rows = count.checked_div(width).unwrap_or(0);

    let mut leaf_shape = shape.to_vec();
    if expanded {
        leaf_shape[..shape.len() - 1].fill(1);
    }

    let leaf_count: usize = leaf_shape.iter().product();
    let leaf = make(leaf_count, &leaf_shape, dtype)
        .requires_grad(true)
        .unwrap();
    let input = if expanded {
        leaf.expand(shape).unwrap()
    } else {
        leaf.clone()
    };
    let reference = make(count, &[rows, width], dtype)
        .requires_grad(true)
        .unwrap();
    let weight = make(width, &[width], dtype).requires_grad(true).unwrap();
    let reference_weight = make(width, &[width], dtype).requires_grad(true).unwrap();

    let output = normalize(&input, &weight);
    let reference_output = normalize(&reference, &reference_weight);

    assert_eq!(output.shape(), shape);
    assert_eq!(output.dtype(), dtype);
    compare(&output, &values(&reference_output));

    let complex =
        dtype.identity() == C64_DTYPE.identity() || dtype.identity() == C128_DTYPE.identity();
    let seeds: Vec<C128> = (0..count)
        .map(|index| {
            C128::new(
                (index % 7) as f64 * 0.25 - 0.75,
                if complex {
                    (index % 3) as f64 * 0.125 - 0.125
                } else {
                    0.0
                },
            )
        })
        .collect();
    let seed = |dims: &[usize]| {
        Tensor::from_iter(seeds.iter().copied(), dims)
            .unwrap()
            .cast(dtype)
            .unwrap()
    };

    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(seed(shape))
                .with_retain(false),
        )
        .unwrap();
    reference_output
        .backward_with(
            BackwardOptions::new()
                .with_seed(seed(&[rows, width]))
                .with_retain(false),
        )
        .unwrap();

    let mut expected = values(&reference.grad().unwrap());
    if expanded {
        let mut summed = vec![C128::new(0.0, 0.0); width];
        for row in expected.chunks(width.max(1)) {
            for (sum, value) in summed.iter_mut().zip(row) {
                *sum += *value;
            }
        }
        expected = summed;
    }

    let gradient = leaf.grad().unwrap();
    assert_eq!(gradient.shape(), leaf_shape);
    assert_eq!(gradient.dtype(), dtype);
    compare(&gradient, &expected);
    compare(
        &weight.grad().unwrap(),
        &values(&reference_weight.grad().unwrap()),
    );
}

#[test]
fn typed_zero_width_rank_five_heap_rank_and_expanded_leaves_keep_forward_and_seeded_vjps() {
    for dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ] {
        for shape in [
            &[2, 1, 2, 1, 4][..],
            &[2, 1, 1, 1, 1, 1, 2, 1, 4],
            &[2, 1, 1, 1, 0],
        ] {
            for expanded in [false, true] {
                check(shape, dtype, expanded);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn huge_empty_zero_width_keeps_forward_and_all_affine_gradients_empty() {
    let shape = [1usize << 32, 1usize << 32, 0];
    for dtype in [
        &F32_DTYPE,
        &F64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ] {
        let input = make(0, &shape, dtype).requires_grad(true).unwrap();
        let weight = make(0, &[0], dtype).requires_grad(true).unwrap();
        let output = normalize(&input, &weight);

        assert_eq!(output.shape(), shape);
        assert_eq!(output.dtype(), dtype);
        assert!(values(&output).is_empty());

        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(make(0, &shape, dtype))
                    .with_retain(false),
            )
            .unwrap();

        for primal in [&input, &weight] {
            let gradient = primal.grad().unwrap();
            assert_eq!(gradient.shape(), primal.shape());
            assert_eq!(gradient.dtype(), dtype);
            assert!(values(&gradient).is_empty());
        }
    }
}
