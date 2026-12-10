//! `arange` source-type by output-dtype matrix on the public API: every built-in source type
//! against every real and integer output dtype, rank and shape, deferred detached output and
//! worker-budget invariance. Representable limits, empty ranges and refusals are in `limits`;
//! `options.device` placement is in `placement`. Expectations come from the documented
//! definition (`start + index * step`, exact in 128-bit integers, one rounding for floats).
mod limits;
mod placement;
mod ranges;
mod refusals;

use train_station::{
    Arange, BF16_DTYPE, Bf16, Dtype, Element, ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, TensorOptions,
    U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};

/// Every built-in real and integer output dtype.
pub(crate) const TARGETS: [&Dtype; 14] = [
    &I8_DTYPE,
    &I16_DTYPE,
    &I32_DTYPE,
    &I64_DTYPE,
    &I128_DTYPE,
    &U8_DTYPE,
    &U16_DTYPE,
    &U32_DTYPE,
    &U64_DTYPE,
    &U128_DTYPE,
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
];

/// A built-in source type with a small-integer constructor and a name.
pub(crate) trait Source: Element {
    const NAME: &'static str;
    const SIGNED: bool;
    fn of(value: i64) -> Self;
}

macro_rules! source {
    ($ty:ty, $signed:expr) => {
        impl Source for $ty {
            const NAME: &'static str = stringify!($ty);
            const SIGNED: bool = $signed;
            fn of(value: i64) -> Self {
                value as $ty
            }
        }
    };
}
source!(i8, true);
source!(i16, true);
source!(i32, true);
source!(i64, true);
source!(i128, true);
source!(u8, false);
source!(u16, false);
source!(u32, false);
source!(u64, false);
source!(u128, false);
source!(f32, true);
source!(f64, true);
impl Source for F16 {
    const NAME: &'static str = "F16";
    const SIGNED: bool = true;
    fn of(value: i64) -> Self {
        F16::from_f64(value as f64)
    }
}

impl Source for Bf16 {
    const NAME: &'static str = "Bf16";
    const SIGNED: bool = true;
    fn of(value: i64) -> Self {
        Bf16::from_f64(value as f64)
    }
}

/// Runs `$body` once per built-in source type with the type bound to `$name`.
macro_rules! each_source {
    ($name:ident, $body:expr) => {{
        fn run<$name: $crate::Source>() {
            $body
        }
        run::<i8>();
        run::<i16>();
        run::<i32>();
        run::<i64>();
        run::<i128>();
        run::<u8>();
        run::<u16>();
        run::<u32>();
        run::<u64>();
        run::<u128>();
        run::<f32>();
        run::<f64>();
        run::<train_station::F16>();
        run::<train_station::Bf16>();
    }};
}

pub(crate) use each_source;

/// Builds a range of source type `S` from small integers into `target`.
pub(crate) fn range<S: Source>(
    (start, end, step): (i64, i64, i64),
    target: &'static Dtype,
) -> Result<Tensor, TensorError> {
    Tensor::arange_with(
        Arange::new(S::of(start), S::of(end), S::of(step)),
        TensorOptions::new(target),
    )
}

/// Reads any built-in real or integer tensor as `f64` (exact for the small values used here).
pub(crate) fn read(tensor: &Tensor) -> Vec<f64> {
    let dtype = tensor.dtype();

    macro_rules! as_f64 {
        ($ty:ty) => {
            tensor
                .to_vec::<$ty>()
                .unwrap()
                .into_iter()
                .map(|value| value as f64)
                .collect()
        };
    }

    if dtype == &I8_DTYPE {
        as_f64!(i8)
    } else if dtype == &I16_DTYPE {
        as_f64!(i16)
    } else if dtype == &I32_DTYPE {
        as_f64!(i32)
    } else if dtype == &I64_DTYPE {
        as_f64!(i64)
    } else if dtype == &I128_DTYPE {
        as_f64!(i128)
    } else if dtype == &U8_DTYPE {
        as_f64!(u8)
    } else if dtype == &U16_DTYPE {
        as_f64!(u16)
    } else if dtype == &U32_DTYPE {
        as_f64!(u32)
    } else if dtype == &U64_DTYPE {
        as_f64!(u64)
    } else if dtype == &U128_DTYPE {
        as_f64!(u128)
    } else if dtype == &F32_DTYPE {
        as_f64!(f32)
    } else if dtype == &F64_DTYPE {
        as_f64!(f64)
    } else if dtype == &F16_DTYPE {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .into_iter()
            .map(|value| f64::from(value.to_f32()))
            .collect()
    } else {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .into_iter()
            .map(|value| f64::from(value.to_f32()))
            .collect()
    }
}

/// Whether a target dtype is unsigned.
pub(crate) fn unsigned(target: &Dtype) -> bool {
    [&U8_DTYPE, &U16_DTYPE, &U32_DTYPE, &U64_DTYPE, &U128_DTYPE].contains(&target)
}

#[test]
fn every_source_reaches_every_target_with_the_documented_values() {
    static CHECKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    each_source!(S, {
        for target in TARGETS {
            // Ascending, integral, representable everywhere.
            let tensor = range::<S>((1, 6, 2), target).unwrap();
            assert_eq!(
                tensor.dtype(),
                target,
                "{} -> {}",
                S::NAME,
                target.identity().name
            );
            assert_eq!(tensor.shape(), [3]);
            assert_eq!(tensor.rank(), 1);
            assert_eq!(read(&tensor), [1.0, 3.0, 5.0], "{}", S::NAME);

            // A step of 1 and a step that does not divide the distance (ceil count).
            assert_eq!(
                read(&range::<S>((0, 4, 1), target).unwrap()),
                [0.0, 1.0, 2.0, 3.0]
            );
            assert_eq!(
                read(&range::<S>((2, 9, 3), target).unwrap()),
                [2.0, 5.0, 8.0]
            );

            // One element: the end is exclusive.
            assert_eq!(read(&range::<S>((7, 8, 5), target).unwrap()), [7.0]);

            if S::SIGNED {
                // Descending, nonnegative.
                assert_eq!(
                    read(&range::<S>((5, 0, -2), target).unwrap()),
                    [5.0, 3.0, 1.0]
                );
            }

            CHECKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    });

    assert_eq!(CHECKED.load(std::sync::atomic::Ordering::Relaxed), 14 * 14);
}

#[test]
fn negative_values_reach_signed_and_float_targets_and_are_refused_by_unsigned_ones() {
    each_source!(S, {
        if !S::SIGNED {
            return;
        }

        for target in TARGETS {
            for (spec, expected) in [
                ((-3, 3, 2), vec![-3.0, -1.0, 1.0]),
                ((3, -4, -3), vec![3.0, 0.0, -3.0]),
                ((-1, -5, -1), vec![-1.0, -2.0, -3.0, -4.0]),
            ] {
                let result = range::<S>(spec, target);

                if unsigned(target) {
                    let error = result.map(|_| ()).unwrap_err();
                    assert_eq!(error.kind(), ErrorKind::Shape, "{} {spec:?}", S::NAME);
                } else {
                    assert_eq!(read(&result.unwrap()), expected, "{} {spec:?}", S::NAME);
                }
            }
        }
    });
}

#[test]
fn the_default_call_uses_the_source_dtype() {
    assert_eq!(
        Tensor::arange(Arange::new(0i8, 3, 1)).unwrap().dtype(),
        &I8_DTYPE
    );
    assert_eq!(
        Tensor::arange(Arange::new(0u128, 3, 1)).unwrap().dtype(),
        &U128_DTYPE
    );
    assert_eq!(
        Tensor::arange(Arange::new(0.0f32, 3.0, 1.0))
            .unwrap()
            .dtype(),
        &F32_DTYPE
    );
    assert_eq!(
        Tensor::arange(Arange::new(
            F16::from_f32(0.0),
            F16::from_f32(3.0),
            F16::from_f32(1.0)
        ))
        .unwrap()
        .dtype(),
        &F16_DTYPE
    );
    assert_eq!(
        Tensor::arange(Arange::new(
            Bf16::from_f32(0.0),
            Bf16::from_f32(3.0),
            Bf16::from_f32(1.0)
        ))
        .unwrap()
        .dtype(),
        &BF16_DTYPE
    );

    let explicit =
        Tensor::arange_with(Arange::new(0i64, 3, 1), TensorOptions::new(&I64_DTYPE)).unwrap();
    let default = Tensor::arange(Arange::new(0i64, 3, 1)).unwrap();
    assert_eq!(
        explicit.to_vec::<i64>().unwrap(),
        default.to_vec::<i64>().unwrap()
    );

    // `TensorOptions::default()` is F32, not the source dtype.
    let options = Tensor::arange_with(Arange::new(0i64, 3, 1), TensorOptions::default()).unwrap();
    assert_eq!(options.dtype(), &F32_DTYPE);
}

#[test]
fn the_output_is_a_rank_one_detached_value_with_no_scalar_or_rank_rule() {
    for count in [0usize, 1, 2, 17, 1000] {
        let tensor = Tensor::arange(Arange::new(0i64, count as i64, 1)).unwrap();
        assert_eq!(tensor.shape(), [count]);
        assert_eq!(tensor.rank(), 1);
        assert_eq!(tensor.numel(), count);
        assert!(tensor.layout().is_contiguous());
        assert!(tensor.grad().is_none());
        assert!(tensor.retain_grad().is_err());
        assert!(tensor.backward().is_err());
    }

    // A float result is a leaf that can opt into tracking, like any constructor output.
    let leaf = Tensor::arange(Arange::new(0.0f32, 3.0, 1.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    assert!(leaf.grad().is_none());

    // The result observes on the default CPU device.
    let tensor = Tensor::arange(Arange::new(0.0f64, 3.0, 1.0)).unwrap();
    let cpu = train_station::default_runtime().unwrap();
    assert_eq!(tensor.device(), cpu.cpu_device().unwrap());
}
