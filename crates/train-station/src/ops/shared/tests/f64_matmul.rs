//! F64 matmul checks that need no LibTorch: the ascending-K FMA chain for every tile edge and
//! layout, bit equality across ISAs and schedules, and the gradient dtype.

#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]

use crate::dtype::F64_DTYPE;
use crate::kernel::DispatchMode;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::tests::contraction_tree::contraction_tree;
use crate::ops::shared::tests::f64_bits::collapsing;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// `left (m x k) @ right (k x n)` as the contract defines it: one ascending-K fused chain
/// per output, or the fused sum tree when the product has one output column.
fn chain_matmul(m: usize, k: usize, n: usize, left: &[f64], right: &[f64]) -> Vec<f64> {
    if n == 1 {
        return (0..m)
            .map(|row| {
                let terms: Vec<(f64, f64)> = (0..k)
                    .map(|index| (left[row * k + index], right[index]))
                    .collect();
                contraction_tree(&terms)
            })
            .collect();
    }

    let mut out = vec![0.0f64; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for index in 0..k {
                acc = left[row * k + index].mul_add(right[index * n + col], acc);
            }

            out[row * n + col] = acc;
        }
    }

    out
}

#[test]
fn matmul_is_the_ascending_k_fma_chain_for_every_tile_edge_and_layout() {
    let shapes = [
        (1usize, 1usize, 1usize),
        (1, 7, 5),
        (5, 3, 64),
        (6, 8, 9),
        (7, 9, 33),
        (13, 17, 257),
        (64, 64, 64),
        (100, 129, 37),
        (3, 1, 40),
        (17, 300, 1),
        (256, 256, 256),
    ];
    for (m, k, n) in shapes {
        let left_values = collapsing(m * k, 5);
        let right_values = collapsing(k * n, 7);
        let want = chain_matmul(m, k, n, &left_values, &right_values);

        let left = Tensor::from_iter(left_values.iter().copied(), &[m, k]).expect("left");
        let right = Tensor::from_iter(right_values.iter().copied(), &[k, n]).expect("right");

        let product = left.matmul(&right).expect("matmul");
        assert_eq!(product.dtype().identity(), F64_DTYPE.identity());
        assert_eq!(
            bits(&product.to_vec::<f64>().expect("values")),
            bits(&want),
            "auto {m}x{k}x{n}"
        );

        // Transposed operands read the same logical matrices through live strides.
        let left_t = Tensor::from_iter(
            (0..k)
                .flat_map(|c| (0..m).map(move |r| (r, c)))
                .map(|(r, c)| left_values[r * k + c]),
            &[k, m],
        )
        .expect("left transposed storage")
        .transpose(0, 1)
        .expect("view");
        let right_t = Tensor::from_iter(
            (0..n)
                .flat_map(|c| (0..k).map(move |r| (r, c)))
                .map(|(r, c)| right_values[r * n + c]),
            &[n, k],
        )
        .expect("right transposed storage")
        .transpose(0, 1)
        .expect("view");

        let strided = left_t.matmul(&right_t).expect("strided matmul");

        assert_eq!(
            bits(&strided.to_vec::<f64>().expect("values")),
            bits(&want),
            "transposed {m}x{k}x{n}"
        );
    }
}

#[test]
fn matmul_kernels_agree_in_bits_across_isas_and_schedules() {
    let (m, k, n) = (100usize, 129usize, 70usize);
    let left_values = collapsing(m * k, 13);
    let right_values = collapsing(k * n, 19);
    let want = bits(&chain_matmul(m, k, n, &left_values, &right_values));
    let mut cases = vec![("matmul_f64_cpu_scalar", "serial-mnk-scalar-cleanup")];
    if Isa::Avx2.host_available() {
        cases.push(("matmul_f64_cpu_avx2", "serial-mnk-avx2-6x8-packed"));
        cases.push(("matmul_f64_cpu_avx2", "serial-mnk-avx2-6x8-direct"));
        cases.push(("matmul_f64_cpu_avx2", "serial-mnk-avx2-short-m"));
    }

    for (kernel, schedule) in cases {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .expect("install")
            .dispatch_mode(DispatchMode::force_schedule(
                (kernel, "1.0.0"),
                (schedule, 1),
            ))
            .build()
            .expect("runtime");

        let got = runtime.enter(|| {
            let left = Tensor::from_iter(left_values.iter().copied(), &[m, k]).expect("left");
            let right = Tensor::from_iter(right_values.iter().copied(), &[k, n]).expect("right");
            left.matmul(&right)
                .expect("matmul")
                .to_vec::<f64>()
                .expect("values")
        });

        assert_eq!(bits(&got), want, "{kernel} {schedule}");
    }
}

#[test]
fn matmul_vectors_batches_and_empty_k_keep_their_dtype() {
    let matrix = Tensor::from_iter((0..24).map(f64::from), &[2, 3, 4]).expect("matrix");
    let vector = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]).expect("vector");
    let projected = matrix.matmul(&vector).expect("batched matrix-vector");

    assert_eq!(projected.shape(), &[2, 3]);
    assert_eq!(
        projected.to_vec::<f64>().expect("values"),
        [20.0, 60.0, 100.0, 140.0, 180.0, 220.0]
    );

    let dot = vector.matmul(&vector).expect("dot");
    assert_eq!(dot.to_vec::<f64>().expect("values"), [30.0]);

    let empty = Tensor::zeros_with(&[3, 0], crate::TensorOptions::new(&F64_DTYPE)).expect("empty");
    let other = Tensor::zeros_with(&[0, 2], crate::TensorOptions::new(&F64_DTYPE)).expect("empty");
    let zeros = empty.matmul(&other).expect("empty K");

    assert_eq!(zeros.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(zeros.to_vec::<f64>().expect("values"), [0.0; 6]);

    let narrow = Tensor::zeros(&[2, 2]).expect("narrow");
    let wide = Tensor::zeros_with(&[2, 2], crate::TensorOptions::new(&F64_DTYPE)).expect("wide");

    let error = narrow
        .matmul(&wide)
        .expect_err("mixed matmul is a dtype error");

    assert_eq!(error.kind(), crate::ErrorKind::Dtype);
}

#[test]
fn matmul_backward_returns_f64_gradients_equal_to_two_chains() {
    use crate::BackwardOptions;

    let (m, k, n) = (5usize, 9usize, 4usize);
    let left_values = collapsing(m * k, 3);
    let right_values = collapsing(k * n, 8);
    let seed_values = collapsing(m * n, 21);

    let left = Tensor::from_iter(left_values.iter().copied(), &[m, k])
        .expect("left")
        .requires_grad(true)
        .expect("leaf");
    let right = Tensor::from_iter(right_values.iter().copied(), &[k, n])
        .expect("right")
        .requires_grad(true)
        .expect("leaf");

    left.matmul(&right)
        .expect("matmul")
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_iter(seed_values.iter().copied(), &[m, n]).expect("seed")),
            retain: false,
        })
        .expect("backward");

    // dL/dA = G B^T and dL/dB = A^T G, each one ascending-K chain over the other axis.
    let b_t: Vec<f64> = (0..n)
        .flat_map(|c| (0..k).map(move |r| (r, c)))
        .map(|(r, c)| right_values[r * n + c])
        .collect();
    let a_t: Vec<f64> = (0..k)
        .flat_map(|c| (0..m).map(move |r| (r, c)))
        .map(|(r, c)| left_values[r * k + c])
        .collect();

    let want_left = chain_matmul(m, n, k, &seed_values, &b_t);
    let want_right = chain_matmul(k, m, n, &a_t, &seed_values);

    let got_left = left.grad().expect("left gradient");
    let got_right = right.grad().expect("right gradient");

    assert_eq!(got_left.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(
        bits(&got_left.to_vec::<f64>().expect("values")),
        bits(&want_left)
    );
    assert_eq!(
        bits(&got_right.to_vec::<f64>().expect("values")),
        bits(&want_right)
    );
}
