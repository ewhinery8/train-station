//! Integer `pow`: wrapping exponentiation, truncating negative tensor exponents and the
//! scalar overload's refusals, against a repeated-multiplication oracle.

use crate::dtype::{BOOL_DTYPE, Bool, Element};
use crate::kernel::DispatchMode;
use crate::runtime::CpuExecutionOptions;
use crate::{BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

fn dtype_error(result: Result<Tensor, TensorError>) -> TensorError {
    match result {
        Err(error) => error,
        Ok(_) => panic!("expected a dtype refusal"),
    }
}

fn power<T: Element>(base: &[T], exponent: &[T]) -> Vec<T> {
    Tensor::from_slice(base)
        .unwrap()
        .pow(&Tensor::from_slice(exponent).unwrap())
        .unwrap()
        .to_vec::<T>()
        .unwrap()
}

/// Every base against every exponent, flattened in row-major order.
fn grid<T: Copy>(bases: &[T], exponents: &[T]) -> (Vec<T>, Vec<T>) {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for &base in bases {
        for &exponent in exponents {
            left.push(base);
            right.push(exponent);
        }
    }
    (left, right)
}

macro_rules! integer_contract {
    ($name:ident, $ty:ty) => {
        #[test]
        fn $name() {
            let bases: [$ty; 8] = [0, 1, 2, 3, 7, <$ty>::MAX, <$ty>::MIN, <$ty>::MAX / 2 + 1];
            let exponents: Vec<$ty> = (0..=40).collect();
            let (left, right) = grid(&bases, &exponents);

            // Repeated multiplication, wrapping modulo 2^bits: independent of squaring.
            let expected: Vec<$ty> = left
                .iter()
                .zip(&right)
                .map(|(&base, &exponent)| {
                    let mut result: $ty = 1;
                    for _ in 0..exponent {
                        result = result.wrapping_mul(base);
                    }
                    result
                })
                .collect();
            assert_eq!(power(&left, &right), expected, "{}", stringify!($ty));

            let scalar = Tensor::from_slice(&bases).unwrap().pow_scalar(3).unwrap();
            let scalar_expected: Vec<$ty> = bases
                .iter()
                .map(|&base| base.wrapping_mul(base).wrapping_mul(base))
                .collect();
            assert_eq!(scalar.to_vec::<$ty>().unwrap(), scalar_expected);

            // A very large exponent has closed forms for these bases.
            let huge = power(&[0, 1, 2, 3], &[<$ty>::MAX; 4]);
            let closed: [$ty; 3] = [0, 1, 0];
            assert_eq!(huge[..3], closed, "{}", stringify!($ty));

            // `0^0` is one.
            assert_eq!(power(&[0 as $ty], &[0 as $ty]), [1], "{}", stringify!($ty));

            let signed = <$ty>::MIN != 0;
            if signed {
                let minus_one = (0 as $ty).wrapping_sub(1);
                let negatives: [$ty; 7] = [
                    minus_one,
                    minus_one.wrapping_mul(2),
                    minus_one.wrapping_mul(3),
                    minus_one.wrapping_mul(8),
                    minus_one.wrapping_mul(9),
                    <$ty>::MIN,
                    <$ty>::MIN + 1,
                ];
                let bases: [$ty; 7] = [
                    0,
                    1,
                    minus_one,
                    2,
                    minus_one.wrapping_mul(2),
                    <$ty>::MAX,
                    <$ty>::MIN,
                ];
                let (left, right) = grid(&bases, &negatives);
                let expected: Vec<$ty> = left
                    .iter()
                    .zip(&right)
                    .map(|(&base, &exponent)| {
                        if base == 1 {
                            1
                        } else if base == minus_one {
                            if exponent % 2 == 0 { 1 } else { minus_one }
                        } else {
                            0
                        }
                    })
                    .collect();

                assert_eq!(power(&left, &right), expected, "{}", stringify!($ty));

                // `MIN` squared wraps to zero in every width.
                assert_eq!(
                    power(&[<$ty>::MIN, <$ty>::MIN], &[2, 3]),
                    [0, 0],
                    "{}",
                    stringify!($ty)
                );
            }
        }
    };
}

integer_contract!(u8_power, u8);
integer_contract!(i8_power, i8);
integer_contract!(u16_power, u16);
integer_contract!(i16_power, i16);
integer_contract!(u32_power, u32);
integer_contract!(i32_power, i32);
integer_contract!(u64_power, u64);
integer_contract!(i64_power, i64);
integer_contract!(u128_power, u128);
integer_contract!(i128_power, i128);

#[test]
fn overflow_wraps_in_the_element_type() {
    assert_eq!(power(&[3i8], &[5]), [-13]);
    assert_eq!(power(&[3u8], &[5]), [243]);
    assert_eq!(power(&[2i32], &[31]), [i32::MIN]);
    assert_eq!(power(&[2i32], &[32]), [0]);
    assert_eq!(power(&[-3i8], &[3]), [-27]);
}

#[test]
fn broadcast_and_empty_shapes() {
    let base = Tensor::from_iter([2i32, 3], &[2, 1]).unwrap();
    let exponent = Tensor::from_iter([0i32, 1, 2], &[1, 3]).unwrap();
    let result = base.pow(&exponent).unwrap();
    assert_eq!(result.shape(), &[2, 3]);
    assert_eq!(result.to_vec::<i32>().unwrap(), [1, 2, 4, 1, 3, 9]);

    let empty = Tensor::from_iter([0i32; 0], &[0, 3]).unwrap();
    assert_eq!(empty.pow(&exponent).unwrap().shape(), &[0, 3]);
    assert_eq!(empty.pow_scalar(2).unwrap().numel(), 0);
}

#[test]
fn scalar_overload_keeps_the_dtype_and_refuses_what_pytorch_refuses() {
    let input = Tensor::from_slice(&[2i32, -2, 0, 3]).unwrap();
    let values = |exponent: i64| input.pow_scalar(exponent).unwrap().to_vec::<i32>().unwrap();
    assert_eq!(values(3), [8, -8, 0, 27]);
    assert_eq!(values(0), [1, 1, 1, 1]);
    assert_eq!(values(1), [2, -2, 0, 3]);

    let negative = dtype_error(input.pow_scalar(-1));
    assert_eq!(negative.kind(), ErrorKind::Dtype);
    assert!(format!("{negative}").contains("negative integer powers"));

    let narrow = Tensor::from_slice(&[3i8, -1, 2]).unwrap();
    assert_eq!(
        narrow.pow_scalar(5).unwrap().to_vec::<i8>().unwrap(),
        [-13, -1, 32]
    );
    assert_eq!(
        narrow.pow_scalar(127).unwrap().to_vec::<i8>().unwrap()[1],
        -1
    );
    assert_eq!(dtype_error(narrow.pow_scalar(128)).kind(), ErrorKind::Dtype);

    let bytes = Tensor::from_slice(&[2u8, 1]).unwrap();
    assert_eq!(
        bytes.pow_scalar(255).unwrap().to_vec::<u8>().unwrap(),
        [0, 1]
    );
    assert_eq!(dtype_error(bytes.pow_scalar(256)).kind(), ErrorKind::Dtype);

    let wide = Tensor::from_slice(&[1i64, -1]).unwrap();
    assert_eq!(
        wide.pow_scalar(i64::MAX).unwrap().to_vec::<i64>().unwrap(),
        [1, -1]
    );
    assert_eq!(
        wide.pow_scalar((1i64 << 53) + 1)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, -1]
    );

    assert_eq!(
        Tensor::from_slice(&[1u64])
            .unwrap()
            .pow_scalar(i64::MAX)
            .unwrap()
            .to_vec::<u64>()
            .unwrap(),
        [1]
    );
}

#[test]
fn bool_pair_power_refuses_while_integer_and_float_scalars_promote() {
    let flags = Tensor::from_slice(&[1i32, 0])
        .unwrap()
        .cast(&BOOL_DTYPE)
        .unwrap();
    assert_eq!(dtype_error(flags.pow(&flags)).kind(), ErrorKind::Dtype);
    assert_eq!(
        flags.pow_scalar(true).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(0)]
    );
    assert_eq!(
        flags.pow_scalar(false).unwrap().to_vec::<Bool>().unwrap(),
        [Bool(1), Bool(1)]
    );
    assert_eq!(
        flags.pow_scalar(2).unwrap().to_vec::<i64>().unwrap(),
        [1, 0]
    );
    assert_eq!(
        flags.pow_scalar(2.0).unwrap().to_vec::<f32>().unwrap(),
        [1.0, 0.0]
    );
}

#[test]
fn bool_scalar_power_keeps_flags_across_empty_tails_and_snapshot_updates() {
    for count in [0, 1, 17, 33] {
        let values: Vec<Bool> = (0..count)
            .map(|index| Bool::from_bool(index % 2 != 0))
            .collect();
        for exponent in [false, true] {
            let mut input = Tensor::from_slice(&values).unwrap();
            let snapshot = input.clone();
            let expected = if exponent {
                values.clone()
            } else {
                vec![Bool(1); count]
            };

            let output = input.pow_scalar(exponent).unwrap();
            assert_eq!(output.dtype().identity(), BOOL_DTYPE.identity());
            assert_eq!(output.to_vec::<Bool>().unwrap(), expected);

            input.pow_scalar_(exponent).unwrap();
            assert_eq!(input.dtype().identity(), BOOL_DTYPE.identity());
            assert_eq!(input.to_vec::<Bool>().unwrap(), expected);
            assert_eq!(snapshot.to_vec::<Bool>().unwrap(), values);
            assert!(!std::rc::Rc::ptr_eq(input.value(), snapshot.value()));

            let previous = input.clone();
            assert_eq!(input.pow_scalar_(1).unwrap_err().kind(), ErrorKind::Dtype);
            assert!(std::rc::Rc::ptr_eq(input.value(), previous.value()));
        }
    }
}

#[test]
fn scalar_integer_inplace_preserves_exact_exponents_and_previous_snapshots() {
    let mut input = Tensor::from_slice(&[-1i64, 0, 1, 2]).unwrap();
    let snapshot = input.clone();
    input.pow_scalar_((1i64 << 53) + 1).unwrap();
    assert_eq!(input.to_vec::<i64>().unwrap(), [-1, 0, 1, 0]);
    assert_eq!(snapshot.to_vec::<i64>().unwrap(), [-1, 0, 1, 2]);

    let previous = input.clone();
    for exponent in [-1i64, i64::MIN] {
        assert_eq!(
            input.pow_scalar_(exponent).unwrap_err().kind(),
            ErrorKind::Dtype
        );
        assert!(std::rc::Rc::ptr_eq(input.value(), previous.value()));
    }
    assert_eq!(input.pow_scalar_(2.0).unwrap_err().kind(), ErrorKind::Dtype);
    assert!(std::rc::Rc::ptr_eq(input.value(), previous.value()));
    input.pow_scalar_(false).unwrap();
    assert_eq!(input.to_vec::<i64>().unwrap(), [1, 1, 1, 1]);
}

#[test]
fn floating_scalar_promotes_integer_power_including_fractional_and_negative_exponents() {
    let input = Tensor::from_slice(&[4i32, 9, 16]).unwrap();
    assert_eq!(
        input.pow_scalar(0.5).unwrap().to_vec::<f32>().unwrap(),
        [2.0, 3.0, 4.0]
    );
    assert_eq!(
        input.pow_scalar(2.0).unwrap().to_vec::<f32>().unwrap(),
        [16.0, 81.0, 256.0]
    );
    assert_eq!(
        input.pow_scalar(-1.0).unwrap().to_vec::<f32>().unwrap(),
        [0.25, 1.0 / 9.0, 0.0625]
    );
    assert_eq!(
        input.pow_scalar(2).unwrap().to_vec::<i32>().unwrap(),
        [16, 81, 256]
    );
}

#[test]
fn forced_kernels_agree_across_worker_counts_and_tails() {
    for (kernel, scalar) in [
        ("pow_int_cpu_portable", false),
        ("pow_scalar_int_cpu_portable", true),
    ] {
        let mut reference: Option<Vec<i32>> = None;
        for workers in [1, 2, 4] {
            let runtime = Runtime::builder()
                .fusion(false)
                .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let mut collected = Vec::new();
                for count in [0usize, 1, 7, 33, 4099] {
                    let bases: Vec<i32> = (0..count as i32).map(|index| index % 11 - 5).collect();
                    let exponents: Vec<i32> = (0..count as i32).map(|index| index % 9).collect();

                    let base = Tensor::from_slice(&bases).unwrap();
                    let result = if scalar {
                        base.pow_scalar(7).unwrap()
                    } else {
                        base.pow(&Tensor::from_slice(&exponents).unwrap()).unwrap()
                    };

                    let expected: Vec<i32> = bases
                        .iter()
                        .zip(&exponents)
                        .map(|(&base, &exponent)| {
                            let exponent = if scalar { 7 } else { exponent };
                            (0..exponent).fold(1i32, |acc, _| acc.wrapping_mul(base))
                        })
                        .collect();

                    let actual = result.to_vec::<i32>().unwrap();
                    assert_eq!(actual, expected, "{kernel} {count}");
                    collected.extend(actual);
                }

                collected
            });

            match &reference {
                Some(first) => assert_eq!(&actual, first, "{kernel} workers {workers}"),
                None => reference = Some(actual),
            }
        }
    }
}
