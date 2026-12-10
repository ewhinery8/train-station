//! Seeded view adjoints with dtype-preserving, independent index maps.

use crate::dtype::{Bf16, C64, C128, Element, F16};
use crate::execution::Value;
use crate::{BackwardOptions, IndexSpec, SliceRange, Tensor, Unfold};

trait ViewElement: Element {
    fn value(real: f64, imaginary: f64) -> Self;
    fn bits(self) -> [u64; 2];
}

macro_rules! real_element {
    ($type:ty, $convert:expr, $bits:expr) => {
        impl ViewElement for $type {
            fn value(real: f64, _: f64) -> Self {
                ($convert)(real)
            }
            fn bits(self) -> [u64; 2] {
                [($bits)(self.to_bits()), 0]
            }
        }
    };
}
real_element!(f32, |value| value as f32, u64::from);
real_element!(f64, std::convert::identity, std::convert::identity);

macro_rules! half_element {
    ($type:ty) => {
        impl ViewElement for $type {
            fn value(real: f64, _: f64) -> Self {
                Self::from_f64(real)
            }
            fn bits(self) -> [u64; 2] {
                [u64::from(self.0), 0]
            }
        }
    };
}
half_element!(F16);
half_element!(Bf16);

macro_rules! complex_element {
    ($type:ty, $convert:expr, $bits:expr) => {
        impl ViewElement for $type {
            fn value(real: f64, imaginary: f64) -> Self {
                Self::new(($convert)(real), ($convert)(imaginary))
            }
            fn bits(self) -> [u64; 2] {
                [($bits)(self.re.to_bits()), ($bits)(self.im.to_bits())]
            }
        }
    };
}
complex_element!(C64, |value| value as f32, u64::from);
complex_element!(C128, std::convert::identity, std::convert::identity);

macro_rules! tracked_views {
    ($name:ident, $type:ty) => {
        #[test]
        fn $name() {
            check_selection::<$type>();
            check_windows::<$type>();
            check_scalar_windows::<$type>();
            check_strided_cotangents::<$type>();
        }
    };
}
tracked_views!(tracked_views_f32, f32);
tracked_views!(tracked_views_f64, f64);
tracked_views!(tracked_views_f16, F16);
tracked_views!(tracked_views_bf16, Bf16);
tracked_views!(tracked_views_c64, C64);
tracked_views!(tracked_views_c128, C128);

fn assert_bits<T: ViewElement>(tensor: &Tensor, expected: &[T]) {
    assert_eq!(tensor.dtype().identity(), T::descriptor().identity());

    let actual: Vec<_> = tensor
        .to_vec::<T>()
        .unwrap()
        .into_iter()
        .map(T::bits)
        .collect();
    let expected: Vec<_> = expected.iter().copied().map(T::bits).collect();

    assert_eq!(actual, expected);
}

fn check_selection<T: ViewElement>() {
    let edges = [
        -0.0,
        f64::MIN_POSITIVE,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    for length in [0, 1, 5, 17] {
        let values: Vec<_> = (0..3 * (length + 2))
            .map(|index| T::value(edges[index % edges.len()], -edges[index % edges.len()]))
            .collect();

        for operation in 0..3 {
            let base = Tensor::from_iter(values.iter().copied(), &[3, length + 2])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let parent = base
                .slice(1, SliceRange::new(1, length + 1))
                .unwrap()
                .transpose(0, 1)
                .unwrap();

            let view = match operation {
                0 => parent.slice(1, SliceRange::new(1, 2)).unwrap(),
                1 => parent.select(-1, -2).unwrap(),
                _ => parent
                    .index(&[
                        IndexSpec::Slice {
                            start: None,
                            end: None,
                            step: -1,
                        },
                        IndexSpec::Index(1),
                    ])
                    .unwrap(),
            };

            let slots: Vec<_> = (0..length)
                .map(|index| {
                    let column = if operation == 2 {
                        length - 1 - index
                    } else {
                        index
                    };
                    length + 2 + column + 1
                })
                .collect();

            assert_bits(
                &view,
                &slots.iter().map(|&slot| values[slot]).collect::<Vec<_>>(),
            );
            assert_eq!(
                Value::realize(base.value()).unwrap().as_ptr(),
                Value::realize(view.value()).unwrap().as_ptr()
            );

            let seeds: Vec<_> = (0..length)
                .map(|index| {
                    let value = edges[index % edges.len()];
                    T::value(value, value)
                })
                .collect();
            let seed = Tensor::from_iter(seeds.iter().copied(), view.shape()).unwrap();
            view.backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

            let mut expected = vec![T::value(0.0, 0.0); base.numel()];
            for (&slot, seed) in slots.iter().zip(seeds) {
                expected[slot] = seed;
            }

            assert_bits(&base.grad().unwrap(), &expected);
        }
    }
}

fn check_windows<T: ViewElement>() {
    for length in [0, 1, 5, 17] {
        for size in [0, 1.min(length), 3.min(length)] {
            for step in [1, 2, 4] {
                let values: Vec<_> = (0..2 * (length + 2))
                    .map(|index| T::value(index as f64, -(index as f64)))
                    .collect();

                let base = Tensor::from_iter(values.iter().copied(), &[2, length + 2])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap();
                let parent = base
                    .slice(1, SliceRange::new(1, length + 1))
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap();

                let view = parent.unfold(Unfold::new(0, size, step)).unwrap();
                let folds = (length - size) / step + 1;
                assert_eq!(view.shape(), &[folds, 2, size]);

                let mut forward = Vec::new();
                let mut seeds = Vec::new();
                let mut sums = vec![(0.0f64, 0.0f64); base.numel()];

                for fold in 0..folds {
                    for row in 0..2 {
                        for within in 0..size {
                            let slot = row * (length + 2) + 1 + fold * step + within;
                            forward.push(values[slot]);
                            let real = (seeds.len() % 7) as f64 - 3.0;
                            let imaginary = (seeds.len() % 5) as f64 * 0.5;
                            seeds.push(T::value(real, imaginary));
                            sums[slot].0 += real;
                            sums[slot].1 += imaginary;
                        }
                    }
                }

                assert_bits(&view, &forward);
                let seed = Tensor::from_iter(seeds, view.shape()).unwrap();
                drop(parent);
                view.backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

                let expected: Vec<_> = sums
                    .into_iter()
                    .map(|(real, imaginary)| T::value(real, imaginary))
                    .collect();

                assert_bits(&base.grad().unwrap(), &expected);
            }
        }
    }
}

fn check_scalar_windows<T: ViewElement>() {
    for size in [0, 1] {
        let scalar = Tensor::scalar(T::value(2.0, -1.0))
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let view = scalar.unfold(Unfold::new(0, size, 1)).unwrap();
        let seed = Tensor::from_iter((0..size).map(|_| T::value(3.0, -2.0)), view.shape()).unwrap();

        view.backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

        let expected = if size == 0 {
            T::value(0.0, 0.0)
        } else {
            T::value(3.0, -2.0)
        };

        assert_bits(&scalar.grad().unwrap(), &[expected]);
    }
}

fn check_strided_cotangents<T: ViewElement>() {
    let base = Tensor::from_iter((0..5).map(|_| T::value(0.0, 0.0)), &[5])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let view = base.unfold(Unfold::new(0, 3, 1)).unwrap();

    let storage = Tensor::from_iter(
        (0..16).map(|index| T::value(index as f64 * 0.5, -(index as f64))),
        &[4, 4],
    )
    .unwrap();
    let seed = storage
        .slice(0, SliceRange::new(1, 4))
        .unwrap()
        .slice(1, SliceRange::new(1, 4))
        .unwrap()
        .transpose(0, 1)
        .unwrap()
        .index(&[IndexSpec::Slice {
            start: None,
            end: None,
            step: -1,
        }])
        .unwrap();

    let mut expected = [(0.0f64, 0.0f64); 5];
    for fold in 0..3 {
        for within in 0..3 {
            let source = (within + 1) * 4 + 3 - fold;
            expected[fold + within].0 += source as f64 * 0.5;
            expected[fold + within].1 -= source as f64;
        }
    }

    view.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    let expected: Vec<_> = expected
        .into_iter()
        .map(|(real, imaginary)| T::value(real, imaginary))
        .collect();

    assert_bits(&base.grad().unwrap(), &expected);

    let scalar = Tensor::scalar(T::value(1.0, 2.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let expanded = scalar
        .expand(&[5])
        .unwrap()
        .unfold(Unfold::new(0, 3, 1))
        .unwrap();
    let seed = Tensor::from_iter((0..9).map(|_| T::value(1.0, -0.5)), expanded.shape()).unwrap();
    expanded
        .backward_with(BackwardOptions {
            seed: Some(seed),
            retain: false,
        })
        .unwrap();

    assert_bits(&scalar.grad().unwrap(), &[T::value(9.0, -4.5)]);
}

#[test]
fn nonoverlapping_wide_windows_copy_seed_bits_and_zero_gaps() {
    check_window_copy::<f64>();
    check_window_copy::<F16>();
    check_window_copy::<Bf16>();
    check_window_copy::<C64>();
    check_window_copy::<C128>();
}

fn check_window_copy<T: ViewElement>() {
    let base = Tensor::from_iter((0..5).map(|_| T::value(0.0, 0.0)), &[5])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let view = base.unfold(Unfold::new(0, 2, 3)).unwrap();

    let values = [
        T::value(-0.0, -0.0),
        T::value(f64::INFINITY, f64::NAN),
        T::value(f64::NAN, f64::NEG_INFINITY),
        T::value(-0.0, -0.0),
    ];
    let seed = Tensor::from_iter(values, &[2, 2]).unwrap();
    view.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    assert_bits(
        &base.grad().unwrap(),
        &[
            values[0],
            values[1],
            T::value(0.0, 0.0),
            values[2],
            values[3],
        ],
    );
}

#[test]
fn overlapping_half_windows_round_after_each_primal_dtype_addition() {
    check_half_cancellation::<F16>(2048.0);
    check_half_cancellation::<Bf16>(256.0);
}

fn check_half_cancellation<T: ViewElement>(large: f64) {
    let base = Tensor::from_iter((0..5).map(|_| T::value(0.0, 0.0)), &[5])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let view = base.unfold(Unfold::new(0, 3, 1)).unwrap();
    let seed = Tensor::from_iter(
        [0.0, 0.0, large, 0.0, 1.0, 0.0, -large, 0.0, 0.0]
            .into_iter()
            .map(|value| T::value(value, 0.0)),
        &[3, 3],
    )
    .unwrap();
    view.backward_with(BackwardOptions {
        seed: Some(seed),
        retain: false,
    })
    .unwrap();

    // In both formats `large + 1` rounds back to `large` before `-large` cancels it.
    let expected: Vec<_> = [0.0; 5]
        .into_iter()
        .map(|value| T::value(value, 0.0))
        .collect();

    assert_bits(&base.grad().unwrap(), &expected);
}

#[test]
fn tracked_view_configuration_invariance() {
    let host = crate::CpuFeatures::detect();

    for features in [
        crate::CpuFeatures::none(),
        host.with_avx2(false).with_avx512f(false),
        host.with_avx512f(false),
    ] {
        for workers in [1, 2] {
            let runtime = crate::Runtime::builder()
                .cpu_features(features)
                .cpu_execution(crate::CpuExecutionOptions::new().with_max_workers(workers))
                .install(crate::BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            runtime.enter(|| {
                check_strided_cotangents::<f32>();
                check_strided_cotangents::<f64>();
                check_strided_cotangents::<F16>();
                check_strided_cotangents::<Bf16>();
                check_strided_cotangents::<C64>();
                check_strided_cotangents::<C128>();
            });
        }
    }
}
