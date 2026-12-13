//! Exact integer clamp, scalar promotion, and snapshot contracts.

use std::fmt::Debug;

use crate::dtype::{Bool, C64, C128, Element};
use crate::kernel::DispatchMode;
use crate::runtime::CpuExecutionOptions;
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor};

fn oracle<T: Copy + Ord>(values: &[T], bounds: (T, T)) -> Vec<T> {
    values
        .iter()
        .map(|&value| {
            if bounds.0 > bounds.1 || value > bounds.1 {
                bounds.1
            } else if value < bounds.0 {
                bounds.0
            } else {
                value
            }
        })
        .collect()
}

fn integer_contract<T: Element + Ord + Debug>(edges: &[T], bounds: (T, T)) {
    for dispatch in [
        DispatchMode::automatic(),
        DispatchMode::force("clamp_int_cpu_portable", "1.0.0"),
    ] {
        for workers in [1, 4] {
            let runtime = Runtime::builder()
                .fusion(false)
                .dispatch_mode(dispatch.clone())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            runtime.enter(|| {
                for count in [0, 1, 7, 17, 65, 32_771] {
                    let values: Vec<T> = edges.iter().copied().cycle().take(count).collect();
                    let input = Tensor::from_slice(&values).unwrap();
                    let expected = oracle(&values, bounds);
                    let output = input.clamp(1, 3).unwrap();
                    assert_eq!(output.dtype(), input.dtype());
                    assert_eq!(output.shape(), input.shape());
                    assert_eq!(output.to_vec::<T>().unwrap(), expected);

                    let mut target = input.clone();
                    target.clamp_(1, 3).unwrap();
                    assert_eq!(target.to_vec::<T>().unwrap(), expected);
                    assert_eq!(input.to_vec::<T>().unwrap(), values);
                    assert_eq!(
                        input.clamp(3, 1).unwrap().to_vec::<T>().unwrap(),
                        vec![bounds.0; count]
                    );
                    assert_eq!(
                        input.clamp(3, 3).unwrap().to_vec::<T>().unwrap(),
                        vec![bounds.1; count]
                    );
                }

                integer_views(edges, bounds);
            });
        }
    }
}

fn integer_views<T: Element + Ord + Debug>(edges: &[T], bounds: (T, T)) {
    let values: Vec<T> = edges.iter().copied().cycle().take(35).collect();
    let input = Tensor::from_iter(values.iter().copied(), &[5, 7]).unwrap();
    let transposed = input.transpose(0, 1).unwrap();
    let offset = input.slice(1, SliceRange::new(1, 6)).unwrap();
    let expanded = Tensor::from_iter(values[..7].iter().copied(), &[1, 7])
        .unwrap()
        .expand(&[5, 7])
        .unwrap();

    for view in [transposed, offset, expanded] {
        let before = view.to_vec::<T>().unwrap();
        let expected = oracle(&before, bounds);
        let mut target = view.clone();
        target.clamp_(1, 3).unwrap();
        assert_eq!(target.shape(), view.shape());
        assert_eq!(target.to_vec::<T>().unwrap(), expected);
        assert_eq!(view.to_vec::<T>().unwrap(), before);
        assert_eq!(input.to_vec::<T>().unwrap(), values);
    }

    let scalar = Tensor::from_iter([edges[0]], &[]).unwrap();
    assert_eq!(scalar.clamp(1, 3).unwrap().shape(), &[] as &[usize]);

    let empty = Tensor::from_iter(std::iter::empty::<T>(), &[0, 3]).unwrap();
    let mut target = empty.clone();
    target.clamp_(1, 3).unwrap();
    assert_eq!(target.shape(), [0, 3]);
    assert!(target.to_vec::<T>().unwrap().is_empty());
}

macro_rules! integer_test {
    ($name:ident, $integer:ty) => {
        #[test]
        fn $name() {
            let edges: &[$integer] = &[
                <$integer>::MIN,
                <$integer>::MIN.wrapping_add(1),
                <$integer>::MAX.wrapping_sub(1),
                <$integer>::MAX,
                0,
                1,
                2,
                3,
                4,
            ];
            integer_contract(edges, (1, 3));
        }
    };
}

integer_test!(u8_extremes_layouts_tails_and_snapshots, u8);
integer_test!(i8_extremes_layouts_tails_and_snapshots, i8);
integer_test!(u16_extremes_layouts_tails_and_snapshots, u16);
integer_test!(i16_extremes_layouts_tails_and_snapshots, i16);
integer_test!(u32_extremes_layouts_tails_and_snapshots, u32);
integer_test!(i32_extremes_layouts_tails_and_snapshots, i32);
integer_test!(u64_extremes_layouts_tails_and_snapshots, u64);
integer_test!(i64_extremes_layouts_tails_and_snapshots, i64);
integer_test!(u128_extremes_layouts_tails_and_snapshots, u128);
integer_test!(i128_extremes_layouts_tails_and_snapshots, i128);

#[test]
fn wide_integer_bounds_and_open_sides_never_round_through_float() {
    let adjacent = (1i64 << 53) + 1;
    let input = Tensor::from_slice(&[0u64, adjacent as u64, u64::MAX]).unwrap();

    assert_eq!(
        input
            .clamp(adjacent, adjacent + 1)
            .unwrap()
            .to_vec::<u64>()
            .unwrap(),
        [adjacent as u64, adjacent as u64, (adjacent + 1) as u64]
    );

    let values = [0u128, i128::MAX as u128, (i128::MAX as u128) + 1, u128::MAX];
    let input = Tensor::from_slice(&values).unwrap();

    assert_eq!(
        input.clamp_min(0).unwrap().to_vec::<u128>().unwrap(),
        values
    );
    assert_eq!(
        input.clamp_max(i64::MAX).unwrap().to_vec::<u128>().unwrap(),
        [0, i64::MAX as u128, i64::MAX as u128, i64::MAX as u128]
    );

    let mut snapshot = input.clone();
    snapshot.clamp_min_(0).unwrap();

    assert_eq!(snapshot.to_vec::<u128>().unwrap(), values);
    assert_eq!(input.to_vec::<u128>().unwrap(), values);

    let input =
        Tensor::from_slice(&[i128::MIN, i64::MIN as i128, i64::MAX as i128, i128::MAX]).unwrap();
    assert_eq!(
        input
            .clamp(i64::MIN, i64::MAX)
            .unwrap()
            .to_vec::<i128>()
            .unwrap(),
        [
            i64::MIN as i128,
            i64::MIN as i128,
            i64::MAX as i128,
            i64::MAX as i128
        ]
    );
}

macro_rules! promoted_integer {
    ($integer:ty) => {{
        let values: &[$integer] = &[<$integer>::MIN, <$integer>::MAX, 0, 1, 2];
        let input = Tensor::from_slice(values).unwrap();

        let output = input.clamp(0.5, 1.5).unwrap();
        assert_eq!(output.dtype(), &crate::F32_DTYPE);

        let expected: Vec<f32> = values
            .iter()
            .map(|&value| (value as f32).clamp(0.5, 1.5))
            .collect();
        assert_eq!(output.to_vec::<f32>().unwrap(), expected);
        assert_eq!(
            input.clamp(0, 1.5).unwrap().to_vec::<f32>().unwrap(),
            values
                .iter()
                .map(|&value| (value as f32).clamp(0.0, 1.5))
                .collect::<Vec<_>>()
        );

        let mut target = input.clone();
        assert_eq!(
            target.clamp_(0.0, 1.0).unwrap_err().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(target.to_vec::<$integer>().unwrap(), values);
        assert_eq!(input.to_vec::<$integer>().unwrap(), values);
    }};
}

#[test]
fn floating_scalar_promotes_every_integer_and_inplace_refuses_the_dtype_change() {
    promoted_integer!(u8);
    promoted_integer!(i8);
    promoted_integer!(u16);
    promoted_integer!(i16);
    promoted_integer!(u32);
    promoted_integer!(i32);
    promoted_integer!(u64);
    promoted_integer!(i64);
    promoted_integer!(u128);
    promoted_integer!(i128);
}

#[test]
fn bool_promotion_and_complex_refusals_preserve_the_snapshot() {
    let input = Tensor::from_slice(&[Bool(0), Bool(1)]).unwrap();
    assert_eq!(input.clamp(-1, 2).unwrap().to_vec::<i64>().unwrap(), [0, 1]);
    assert_eq!(
        input.clamp(0.5, 1.5).unwrap().to_vec::<f32>().unwrap(),
        [0.5, 1.0]
    );

    let mut target = input.clone();
    assert_eq!(target.clamp_(0, 1).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(target.to_vec::<Bool>().unwrap(), [Bool(0), Bool(1)]);

    for input in [
        Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap(),
        Tensor::from_slice(&[C128::new(1.0, 0.0)]).unwrap(),
    ] {
        assert_eq!(
            input.clamp(0, 1).expect_err("complex clamp").kind(),
            ErrorKind::Dtype
        );

        let mut target = input.clone();
        assert_eq!(target.clamp_(0, 1).unwrap_err().kind(), ErrorKind::Dtype);
        assert_eq!(target.dtype(), input.dtype());
    }
}

#[test]
fn scalar_range_errors_leave_unsigned_and_narrow_integer_snapshots_unchanged() {
    for dtype in [
        &crate::U8_DTYPE,
        &crate::U16_DTYPE,
        &crate::U32_DTYPE,
        &crate::U64_DTYPE,
        &crate::U128_DTYPE,
    ] {
        let input = Tensor::from_slice(&[1u8, 2]).unwrap().cast(dtype).unwrap();
        let mut target = input.clone();
        assert_eq!(target.clamp_(-1, 3).unwrap_err().kind(), ErrorKind::Dtype);
        assert_eq!(
            target
                .cast(&crate::U8_DTYPE)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [1, 2]
        );
    }

    for (dtype, bound) in [
        (&crate::U8_DTYPE, 256),
        (&crate::I8_DTYPE, 128),
        (&crate::U16_DTYPE, 65_536),
        (&crate::I16_DTYPE, 32_768),
        (&crate::U32_DTYPE, 1i64 << 32),
        (&crate::I32_DTYPE, 1i64 << 31),
    ] {
        let input = Tensor::from_slice(&[1u8, 2]).unwrap().cast(dtype).unwrap();
        let mut target = input.clone();
        assert_eq!(
            target.clamp_(0, bound).unwrap_err().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            target
                .cast(&crate::U8_DTYPE)
                .unwrap()
                .to_vec::<u8>()
                .unwrap(),
            [1, 2]
        );
    }
}
