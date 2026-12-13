use crate::dtype::{C64, C128, Complex};
use crate::kernel::DispatchMode;
use crate::runtime::{BuiltinCpuProvider, CpuFeatures, Runtime};
use crate::tensor::Layout;
use crate::{BackwardOptions, Tensor};

fn paths() -> Vec<(&'static str, &'static str)> {
    let mut paths = vec![
        ("matmul_complex_cpu", "complex-tile"),
        ("matmul_complex_packed_cpu", "complex-packed-scalar"),
    ];
    let host = CpuFeatures::detect();
    if host.avx2() && host.fma() {
        paths.extend([
            ("matmul_complex_avx2", "complex-avx2-tile"),
            ("matmul_complex_packed_sse", "complex-packed-sse"),
            ("matmul_complex_packed_avx2", "complex-packed-avx2"),
        ]);
    }

    paths
}

fn runtime((kernel, suffix): (&str, &str), workers: u32) -> Option<Runtime> {
    let schedule = match workers {
        1 => format!("serial-{suffix}"),
        _ => format!("team{workers}-{suffix}"),
    };
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_trace_limit(128)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (&schedule, workers),
        ))
        .build()
        .unwrap();
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());

    (workers as usize <= limit).then_some(runtime)
}

fn assert_selected(runtime: &Runtime, kernel: &str, workers: u32) {
    let paths = runtime.selected_paths();
    let products: Vec<_> = paths
        .iter()
        .filter(|path| path.name.starts_with("matmul_complex"))
        .collect();
    assert!(!products.is_empty(), "no complex contraction was executed");
    for path in products {
        assert_eq!(path.name, kernel);
        assert_eq!(path.workers(), workers);
    }
}

fn bytes<C: Complex>(values: &[C]) -> Vec<u8> {
    // SAFETY: C64 and C128 are repr(C) pairs without padding, all initialized by the tensor.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }.to_vec()
}

fn values<C: Complex>(count: usize, salt: usize) -> Vec<C> {
    (0..count)
        .map(|index| {
            C::from_parts(
                ((index * 7 + salt) % 23) as f64 / 7.0 - 1.5,
                ((index * 11 + salt) % 19) as f64 / 11.0 - 0.75,
            )
        })
        .collect()
}

fn matrix<C: Complex>((rows, inner, columns): (usize, usize, usize)) -> Vec<C> {
    let mut left = values::<C>(rows * inner, 3);
    if let Some(first) = left.first_mut() {
        *first = C::from_parts(-0.0, 0.0);
    }
    if let Some(second) = left.get_mut(1) {
        let tiny = if size_of::<C>() == 8 {
            f32::from_bits(1) as f64
        } else {
            f64::from_bits(1)
        };
        *second = C::from_parts(tiny, -tiny);
    }
    let left = Tensor::from_iter(left, &[rows, inner]).unwrap();
    let right = Tensor::from_iter(values::<C>(inner * columns, 5), &[inner, columns]).unwrap();

    left.matmul(&right).unwrap().to_vec::<C>().unwrap()
}

fn boundaries<C: Complex>() {
    for shape in [
        (0, 65, 9),
        (5, 0, 9),
        (5, 65, 0),
        (1, 1, 1),
        (5, 63, 9),
        (17, 64, 33),
        (19, 65, 67),
        (5, 129, 13),
        (3, 257, 5),
    ] {
        let reference = runtime(("matmul_complex_cpu", "complex-tile"), 1).unwrap();
        let expected = reference.enter(|| bytes(&matrix::<C>(shape)));
        for path in paths() {
            for workers in [1, 2, 4] {
                let Some(runtime) = runtime(path, workers) else {
                    continue;
                };
                let actual = runtime.enter(|| bytes(&matrix::<C>(shape)));
                assert_eq!(actual, expected, "{shape:?}/{path:?}/{workers}");
                if shape.0 != 0 && shape.2 != 0 {
                    assert_selected(&runtime, path.0, workers);
                }
            }
        }
    }
}

#[test]
fn c64_packed_boundaries_preserve_the_incumbent_chain() {
    boundaries::<C64>();
}

#[test]
fn c128_packed_boundaries_preserve_the_incumbent_chain() {
    boundaries::<C128>();
}

fn layouts<C: Complex>(case: usize) -> Vec<C> {
    let (left, right) = match case {
        0 => (
            Tensor::from_iter(values::<C>(2 * 17 * 65, 1), &[2, 1, 17, 65]).unwrap(),
            Tensor::from_iter(values::<C>(3 * 65 * 33, 2), &[1, 3, 65, 33]).unwrap(),
        ),
        1 => {
            let storage = Tensor::from_iter(values::<C>(17 * 65 + 2, 1), &[17 * 65 + 2]).unwrap();
            let width = size_of::<C>();
            let layout = Layout::with_offset_strides(
                &[17, 65],
                17 * 65 * width,
                &[-((65 * width) as isize), -(width as isize)],
                width,
            )
            .unwrap();
            let left = Tensor::from_value(crate::execution::Value::alias_layout(
                storage.value(),
                layout,
            ));
            let right = Tensor::from_iter(values::<C>(33 * 65, 2), &[33, 65])
                .unwrap()
                .transpose(0, 1)
                .unwrap();
            (left, right)
        }
        2 => (
            Tensor::from_iter(values::<C>(65, 1), &[65]).unwrap(),
            Tensor::from_iter(values::<C>(2 * 65 * 33, 2), &[2, 65, 33]).unwrap(),
        ),
        3 => (
            Tensor::from_iter(values::<C>(2 * 17 * 65, 1), &[2, 17, 65]).unwrap(),
            Tensor::from_iter(values::<C>(65, 2), &[65]).unwrap(),
        ),
        4 => (
            Tensor::from_iter(values::<C>(65, 1), &[65]).unwrap(),
            Tensor::from_iter(values::<C>(65, 2), &[65]).unwrap(),
        ),
        _ => (
            Tensor::from_iter(Vec::<C>::new(), &[0, 17, 65]).unwrap(),
            Tensor::from_iter(values::<C>(65 * 33, 2), &[1, 65, 33]).unwrap(),
        ),
    };

    left.matmul(&right).unwrap().to_vec::<C>().unwrap()
}

fn layout_invariance<C: Complex>() {
    for case in 0..6 {
        let reference = runtime(("matmul_complex_cpu", "complex-tile"), 1).unwrap();
        let expected = reference.enter(|| bytes(&layouts::<C>(case)));
        for path in paths() {
            let runtime = runtime(path, 1).unwrap();
            let actual = runtime.enter(|| bytes(&layouts::<C>(case)));
            assert_eq!(actual, expected, "layout {case}/{path:?}");
            if case != 5 {
                assert_selected(&runtime, path.0, 1);
            }
        }
    }
}

#[test]
fn split_panels_preserve_broadcast_negative_stride_offset_and_projection() {
    layout_invariance::<C64>();
    layout_invariance::<C128>();
}

#[derive(Debug, PartialEq, Eq)]
struct Observed {
    output: Vec<u8>,
    left: Option<Vec<u8>>,
    right: Option<Vec<u8>>,
}

fn seeded<C: Complex>((track_left, track_right): (bool, bool)) -> Observed {
    let left = Tensor::from_iter(values::<C>(65 * 9, 1), &[65, 9])
        .unwrap()
        .requires_grad(track_left)
        .unwrap();
    let right = Tensor::from_iter(values::<C>(9 * 65, 2), &[9, 65])
        .unwrap()
        .requires_grad(track_right)
        .unwrap();
    let output = left.matmul(&right).unwrap();
    let seed = Tensor::from_iter(values::<C>(65 * 65, 3), &[65, 65]).unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    Observed {
        output: bytes(&output.to_vec::<C>().unwrap()),
        left: left
            .grad()
            .map(|gradient| bytes(&gradient.to_vec::<C>().unwrap())),
        right: right
            .grad()
            .map(|gradient| bytes(&gradient.to_vec::<C>().unwrap())),
    }
}

fn gradient_invariance<C: Complex>() {
    for demand in [(true, true), (true, false), (false, true)] {
        let reference = runtime(("matmul_complex_cpu", "complex-tile"), 1).unwrap();
        let expected = reference.enter(|| seeded::<C>(demand));
        for path in paths() {
            for workers in [1, 2, 4] {
                let Some(runtime) = runtime(path, workers) else {
                    continue;
                };
                assert_eq!(
                    runtime.enter(|| seeded::<C>(demand)),
                    expected,
                    "{path:?}/{workers}/{demand:?}"
                );
                assert_selected(&runtime, path.0, workers);
            }
        }
    }
}

#[test]
fn c64_packed_seeded_requested_vjps_preserve_conjugation_and_k_block_carries() {
    gradient_invariance::<C64>();
}

#[test]
fn c128_packed_seeded_requested_vjps_preserve_conjugation_and_k_block_carries() {
    gradient_invariance::<C128>();
}

fn exact_values<C: Complex>(count: usize, salt: usize) -> Vec<C> {
    (0..count)
        .map(|index| {
            C::from_parts(
                ((index + salt) % 7) as f64 * 0.125 - 0.375,
                ((index * 3 + salt) % 5) as f64 * 0.125 - 0.25,
            )
        })
        .collect()
}

fn exact_product<C: Complex>(shape: (usize, usize, usize), left: &[C], right: &[C]) -> Vec<C> {
    let (rows, inner, columns) = shape;
    let mut output = vec![C::ZERO; rows * columns];
    for row in 0..rows {
        for column in 0..columns {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for index in 0..inner {
                let (left_real, left_imaginary) = left[row * inner + index].parts();
                let (right_real, right_imaginary) = right[index * columns + column].parts();
                real += left_real * right_real - left_imaginary * right_imaginary;
                imaginary += left_real * right_imaginary + left_imaginary * right_real;
            }
            output[row * columns + column] = C::from_parts(real, imaginary);
        }
    }

    output
}

fn independent<C: Complex>() {
    // These dyadic coordinates and extents are exact in both component widths, so this
    // separate polynomial oracle needs no rounding bound or dependency on accumulate().
    let shape = (5, 9, 13);
    let left = exact_values::<C>(shape.0 * shape.1, 1);
    let right = exact_values::<C>(shape.1 * shape.2, 2);
    let seed = exact_values::<C>(shape.0 * shape.2, 3);
    let expected = exact_product(shape, &left, &right);
    let transposed_right: Vec<_> = (0..shape.2 * shape.1)
        .map(|index| right[(index % shape.1) * shape.2 + index / shape.1].conj())
        .collect();
    let transposed_left: Vec<_> = (0..shape.1 * shape.0)
        .map(|index| left[(index % shape.0) * shape.1 + index / shape.0].conj())
        .collect();
    let left_gradient = exact_product((shape.0, shape.2, shape.1), &seed, &transposed_right);
    let right_gradient = exact_product((shape.1, shape.0, shape.2), &transposed_left, &seed);

    for path in paths() {
        let runtime = runtime(path, 1).unwrap();
        runtime.enter(|| {
            let left = Tensor::from_iter(left.clone(), &[shape.0, shape.1])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let right = Tensor::from_iter(right.clone(), &[shape.1, shape.2])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = left.matmul(&right).unwrap();
            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_iter(seed.clone(), &[shape.0, shape.2]).unwrap()),
                    retain: false,
                })
                .unwrap();
            assert!(output.to_vec::<C>().unwrap() == expected);
            assert!(left.grad().unwrap().to_vec::<C>().unwrap() == left_gradient);
            assert!(right.grad().unwrap().to_vec::<C>().unwrap() == right_gradient);
        });
        assert_selected(&runtime, path.0, 1);
    }
}

#[test]
fn packed_forward_and_vjp_match_an_independent_exact_coordinate_polynomial() {
    independent::<C64>();
    independent::<C128>();
}

fn nonfinite<C: Complex>() {
    let left_values = [
        C::from_parts(f64::NAN, 1.0),
        C::from_parts(2.0, f64::INFINITY),
        C::from_parts(-0.0, 0.0),
        C::from_parts(1.0, -0.0),
    ];
    let right_values = vec![C::from_parts(0.5, -0.25); 9];
    let execute = || {
        let left = Tensor::from_iter(left_values, &[4, 1]).unwrap();
        let right = Tensor::from_iter(right_values.clone(), &[1, 9]).unwrap();
        left.matmul(&right).unwrap().to_vec::<C>().unwrap()
    };
    let reference = runtime(("matmul_complex_packed_cpu", "complex-packed-scalar"), 1).unwrap();
    let expected = reference.enter(execute);
    for path in paths().into_iter().filter(|path| path.0.contains("packed")) {
        let runtime = runtime(path, 1).unwrap();
        assert_eq!(runtime.enter(|| bytes(&execute())), bytes(&expected));
        assert_selected(&runtime, path.0, 1);
    }
}

#[test]
fn packed_nonfinite_components_are_bitwise_invariant_across_full_vectors_and_tails() {
    nonfinite::<C64>();
    nonfinite::<C128>();
}

#[test]
fn packed_schedules_preserve_automatic_selection_and_the_portable_fallback() {
    for features in [CpuFeatures::ALL, CpuFeatures::NONE] {
        let runtime = Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .cpu_features(features)
            .dispatch_trace_limit(8)
            .build()
            .unwrap();
        runtime.enter(|| {
            let _ = matrix::<C64>((17, 65, 33));
            let _ = matrix::<C128>((17, 65, 33));
        });
        let paths = runtime.selected_paths();
        assert!(!paths.is_empty());
        assert!(paths.iter().all(|path| !path.name.contains("packed")));

        if features == CpuFeatures::NONE {
            assert!(
                paths
                    .iter()
                    .all(|path| !path.name.contains("avx2") && !path.name.contains("sse"))
            );
        }
    }
}
