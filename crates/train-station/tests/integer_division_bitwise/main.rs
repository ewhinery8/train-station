//! Critical contracts of integer `div`, `div_trunc`, `fmod` (here), the shifts
//! (`shifts.rs`) and the bitwise family with the in-place and gradient contracts
//! (`bitwise.rs`): the lowest failing logical index for an integer quotient or fmod by zero
//! and for `MIN / -1` at the first element, in a vector tail and in a worker partition (with the
//! output unpublished and the inputs untouched), the IEEE result of true division by zero,
//! the defined result of an out-of-range shift count at every width,
//! lane and worker count, the Bool semantics, in-place failure and the absence of a gradient
//! edge.

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{Bool, BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorError};

/// Runs `body` on a runtime capped at four workers that forces `schedule` on `kernel`. A team
/// is granted only when the shared executor has idle workers, so an ineligible grant is retried
/// rather than skipped.
fn forced<T>(
    kernel: &str,
    schedule: (&str, u32),
    body: impl Fn() -> Result<T, TensorError>,
) -> Result<T, TensorError> {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_mode(DispatchMode::force_schedule((kernel, "1.0.0"), schedule))
        .build()
        .unwrap();

    let mut outcome = runtime.enter(&body);
    for _ in 0..200 {
        if !outcome
            .as_ref()
            .is_err_and(|error| error.to_string().contains("ineligible"))
        {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        outcome = runtime.enter(&body);
    }

    outcome
}

fn index_of(error: &TensorError) -> usize {
    assert_eq!(error.kind(), ErrorKind::Execution, "{error}");
    let text = error.to_string();
    text.rsplit("index ")
        .next()
        .and_then(|tail| tail.trim().parse().ok())
        .unwrap_or_else(|| panic!("no index in `{text}`"))
}

/// Schedules the failing positions must agree on: serial and, where the build has them, 2 and
/// 4 workers.
fn schedules() -> Vec<(&'static str, u32)> {
    let mut all = vec![("serial-scalar-cleanup", 1)];
    if cfg!(feature = "parallel") {
        all.push(("team2-scalar-cleanup", 2));
        all.push(("team4-scalar-cleanup", 4));
    }
    all
}

/// 300_003 elements: a vector tail of three on every width, and worker 2 of two owns
/// 150_002.. so a zero planted there lies in a later partition than the first worker's.
const LONG: usize = 300_003;

#[test]
fn a_zero_divisor_names_the_lowest_logical_index_and_publishes_nothing() {
    let dividend = Tensor::from_slice(&vec![7i32; LONG]).unwrap();

    for (kernel, op) in [
        ("div_trunc_int_cpu_portable", "div_trunc"),
        ("fmod_int_cpu_portable", "fmod"),
        ("remainder_int_cpu_portable", "remainder"),
        ("div_floor_int_cpu_portable", "div_floor"),
    ] {
        let call = |left: &Tensor, right: &Tensor| match op {
            "div_trunc" => left.div_trunc(right),
            "fmod" => left.fmod(right),
            "div_floor" => left.div_floor(right),
            _ => left.remainder(right),
        };
        let eval = |result: Tensor| result.to_vec::<i32>().map(|_| ());

        // First element, last element of the tail, and worker 2's partition (with a later
        // zero that must not win).
        for zeros in [
            vec![0],
            vec![LONG - 1],
            vec![200_000, 250_000],
            vec![LONG - 3],
        ] {
            let mut divisors = vec![3i32; LONG];

            for &position in &zeros {
                divisors[position] = 0;
            }

            let right = Tensor::from_slice(&divisors).unwrap();

            for schedule in schedules() {
                let error = forced(kernel, schedule, || {
                    eval(call(&dividend, &right)?).map(|()| 0)
                })
                .expect_err("a zero divisor");
                assert_eq!(index_of(&error), zeros[0], "{op} {schedule:?}");
                assert_eq!(right.to_vec::<i32>().unwrap(), divisors, "inputs untouched");
            }
        }

        // The repaired divisor evaluates: nothing was left half published.
        let ok = Tensor::from_slice(&vec![3i32; LONG]).unwrap();
        forced(kernel, *schedules().last().unwrap(), || {
            eval(call(&dividend, &ok)?)
        })
        .unwrap_or_else(|error| panic!("{op}: {error}"));
    }
}

/// The IEEE quotient of two integers converted to `f32`: `+-inf` for a nonzero dividend, NaN for
/// `0 / 0`.
fn ieee_quotient(left: i32, right: i32) -> f32 {
    left as f32 / right as f32
}

fn assert_quotients(actual: &[f32], (left, right): (&[i32], &[i32]), context: &str) {
    for (index, value) in actual.iter().enumerate() {
        let expected = ieee_quotient(left[index], right[index]);
        let same = if expected.is_nan() {
            value.is_nan()
        } else {
            value.to_bits() == expected.to_bits()
        };

        assert!(
            same,
            "{context} index {index}: {value} for {} / {}",
            left[index], right[index]
        );
    }
}

#[test]
fn integer_true_division_by_zero_is_the_ieee_quotient_on_every_lane_and_schedule() {
    // Dividends of both signs and zero, so the quotient is +inf, -inf and NaN.
    let dividend: Vec<i32> = (0..LONG as i32)
        .map(|index| [7, -7, 0][index as usize % 3])
        .collect();
    let left = Tensor::from_slice(&dividend).unwrap();

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let mut kernels = vec!["div_int_cpu_portable"];
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let kernels = vec!["div_int_cpu_portable"];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::is_x86_feature_detected!("avx2") {
        kernels.push("div_int_cpu_avx2");
    }

    for kernel in kernels {
        // First element, last element of the tail, a later partition, and every element.
        for zeros in [
            vec![0],
            vec![LONG - 1],
            vec![200_000, 250_000],
            (0..LONG).collect(),
        ] {
            let mut divisors = vec![3i32; LONG];

            for &position in &zeros {
                divisors[position] = 0;
            }

            let right = Tensor::from_slice(&divisors).unwrap();

            for schedule in schedules() {
                let actual = forced(kernel, schedule, || left.div(&right)?.to_vec::<f32>())
                    .unwrap_or_else(|error| panic!("{kernel} {schedule:?}: {error}"));

                assert_quotients(
                    &actual,
                    (&dividend, &divisors),
                    &format!("{kernel} {schedule:?}"),
                );
            }
        }
    }

    // Every integer width, Bool included, and the in-place update: `x / 0` is the quotient too.
    macro_rules! true_division_by_zero_for_each_type {
        ($($ty:ty),*) => {$({
            let left = Tensor::from_slice(&[5 as $ty, 0, 5, 1]).unwrap();
            let right = Tensor::from_slice(&[0 as $ty, 0, 1, 0]).unwrap();
            let out = left.div(&right).unwrap().to_vec::<f32>().unwrap();

            assert_eq!(out[0], f32::INFINITY, "{}", stringify!($ty));
            assert!(out[1].is_nan(), "{}", stringify!($ty));
            assert_eq!(out[2], 5.0);
            assert_eq!(out[3], f32::INFINITY);
        })*};
    }

    true_division_by_zero_for_each_type!(i8, u8, i16, u16, i32, u32, i64, u64, i128, u128);

    let bools = Tensor::from_slice(&[Bool(1), Bool(0)]).unwrap();
    let zeros = Tensor::from_slice(&[Bool(0), Bool(0)]).unwrap();
    let out = bools.div(&zeros).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(out[0], f32::INFINITY);
    assert!(out[1].is_nan());

    let signed = Tensor::from_slice(&[-5i32, 5]).unwrap();
    let zero = Tensor::from_slice(&[0i32, 0]).unwrap();
    let out = signed.div(&zero).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(out, [f32::NEG_INFINITY, f32::INFINITY]);
}

#[test]
fn a_zero_divisor_in_a_short_vector_tail_and_a_strided_layout() {
    for length in [1usize, 7, 8, 9, 31, 32, 33, 63, 65] {
        let left = Tensor::from_slice(&vec![5u8; length]).unwrap();

        for last in [0, length - 1] {
            let mut divisors = vec![2u8; length];
            divisors[last] = 0;
            let right = Tensor::from_slice(&divisors).unwrap();

            for result in [
                left.div_trunc(&right),
                left.fmod(&right),
                left.remainder(&right),
                left.div_floor(&right),
            ] {
                let error = result.unwrap().to_vec::<u8>().unwrap_err();
                assert_eq!(index_of(&error), last, "length {length}");
            }

            let quotient = left.div(&right).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(quotient[last], f32::INFINITY, "length {length}");
        }
    }

    // A transposed divisor fails at its logical, not its storage, position.
    let left = Tensor::from_slice(&[1i64; 6])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    let storage = Tensor::from_slice(&[1i64, 1, 1, 0, 1, 1]).unwrap();
    let right = storage.reshape(&[3, 2]).unwrap().transpose(0, 1).unwrap();

    let error = left.div_trunc(&right).unwrap().to_vec::<i64>().unwrap_err();
    // storage 3 is row 1 of the [3, 2] view, column 1 of its transpose: logical 1 * 3 + 1.
    assert_eq!(index_of(&error), 4);

    let error = left.remainder(&right).unwrap().to_vec::<i64>().unwrap_err();
    assert_eq!(index_of(&error), 4);

    let error = left.div_floor(&right).unwrap().to_vec::<i64>().unwrap_err();
    assert_eq!(index_of(&error), 4);
}

#[test]
fn signed_min_over_minus_one_is_an_error_for_div_trunc_and_zero_for_fmod_and_remainder() {
    macro_rules! min_over_minus_one_for_each_signed_type {
        ($($ty:ty),*) => {$({
            let minimum = Tensor::from_slice(&[<$ty>::MIN, 7, <$ty>::MIN]).unwrap();
            let divisor = Tensor::from_slice(&[-1 as $ty, -1, 1]).unwrap();

            let error = minimum.div_trunc(&divisor).unwrap().to_vec::<$ty>().unwrap_err();
            assert_eq!(index_of(&error), 0, "{}", stringify!($ty));

            // MIN / 1 and 7 / -1 alone are fine.
            let fine = Tensor::from_slice(&[7 as $ty, <$ty>::MIN]).unwrap()
                .div_trunc(&Tensor::from_slice(&[-1 as $ty, 1]).unwrap()).unwrap();
            assert_eq!(fine.to_vec::<$ty>().unwrap(), [-7 as $ty, <$ty>::MIN]);
            assert_eq!(
                minimum.fmod(&divisor).unwrap().to_vec::<$ty>().unwrap(),
                [0 as $ty, 0, 0]
            );
            assert_eq!(
                minimum.remainder(&divisor).unwrap().to_vec::<$ty>().unwrap(),
                [0 as $ty, 0, 0]
            );
            assert_eq!(minimum.div_floor(&divisor).unwrap().to_vec::<$ty>().unwrap(), [<$ty>::MIN, -7 as $ty, <$ty>::MIN]);

            let quotient = minimum.div(&divisor).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(quotient[0], -(<$ty>::MIN as f32));
        })*};
    }

    min_over_minus_one_for_each_signed_type!(i8, i16, i32, i64, i128);
}

#[test]
fn truncating_division_and_fmod_follow_the_dividend_sign() {
    let left = Tensor::from_slice(&[7i32, -7, 7, -7, 6, -6]).unwrap();
    let right = Tensor::from_slice(&[2i32, 2, -2, -2, 3, 3]).unwrap();

    assert_eq!(
        left.div_trunc(&right).unwrap().to_vec::<i32>().unwrap(),
        [3, -3, -3, 3, 2, -2]
    );
    assert_eq!(
        left.fmod(&right).unwrap().to_vec::<i32>().unwrap(),
        [1, -1, 1, -1, 0, 0]
    );
    assert_eq!(
        left.div(&right).unwrap().to_vec::<f32>().unwrap(),
        [3.5, -3.5, -3.5, 3.5, 2.0, -2.0]
    );

    // A mixed integer pair promotes first.
    let wide = Tensor::from_slice(&[10i64, 11]).unwrap();
    let narrow = Tensor::from_slice(&[3i8, 4]).unwrap();
    assert_eq!(
        wide.div_trunc(&narrow).unwrap().to_vec::<i64>().unwrap(),
        [3, 2]
    );

    // An integer with a float promotes to the float and divides there, as in PyTorch.
    let float = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    assert_eq!(
        wide.div_trunc(&float).unwrap().to_vec::<f32>().unwrap(),
        [10.0, 5.0]
    );
    assert_eq!(
        float.div_trunc(&float).unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0]
    );

    assert_eq!(
        Tensor::from_slice(&[Bool(1)])
            .unwrap()
            .div_trunc(&Tensor::from_slice(&[Bool(1)]).unwrap())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Dtype
    );
}

/// The floor remainder of every integer width: the sign of the divisor, the truncating answer
/// for an unsigned pair, promotion of mixed pairs, an integer beside a float answered in the
/// float, Bool and half refused, and the operator forms.
#[test]
fn floor_remainder_follows_the_divisor_sign_at_every_width() {
    macro_rules! signed {
        ($($ty:ty),*) => {$({
            let left = Tensor::from_slice(&[7 as $ty, -7, 7, -7, 6, -6, 0, <$ty>::MIN, <$ty>::MAX]).unwrap();
            let right = Tensor::from_slice(&[3 as $ty, 3, -3, -3, 3, -3, 5, 3, <$ty>::MIN]).unwrap();

            let expected = [
                1 as $ty,
                2,
                -2,
                -1,
                0,
                0,
                0,
                // `MIN % 3` is the floor of an exact negative remainder, `MAX % MIN` is `MAX + MIN`.
                (((<$ty>::MIN as i128) % 3 + 3) % 3) as $ty,
                -1,
            ];

            assert_eq!(
                left.remainder(&right).unwrap().to_vec::<$ty>().unwrap(),
                expected,
                "{}",
                stringify!($ty)
            );

            // The truncating control keeps the dividend's sign.
            assert_eq!(left.fmod(&right).unwrap().to_vec::<$ty>().unwrap()[1], -1 as $ty);
        })*};
    }

    signed!(i8, i16, i32, i64, i128);

    macro_rules! unsigned {
        ($($ty:ty),*) => {$({
            let left = Tensor::from_slice(&[7 as $ty, 6, 0, <$ty>::MAX]).unwrap();
            let right = Tensor::from_slice(&[3 as $ty, 3, 5, 2]).unwrap();
            let remainder = left.remainder(&right).unwrap().to_vec::<$ty>().unwrap();
            assert_eq!(remainder, [1 as $ty, 0, 0, 1], "{}", stringify!($ty));
            assert_eq!(remainder, left.fmod(&right).unwrap().to_vec::<$ty>().unwrap());
        })*};
    }

    unsigned!(u8, u16, u32, u64, u128);

    // A mixed integer pair promotes first (`-7i8 % 3i64` is an `i64` 2).
    let narrow = Tensor::from_slice(&[-7i8, 7]).unwrap();
    let wide = Tensor::from_slice(&[3i64, -3]).unwrap();
    assert_eq!(
        narrow.remainder(&wide).unwrap().to_vec::<i64>().unwrap(),
        [2, -2]
    );

    // An integer beside a float is answered in the float dtype.
    let float = Tensor::from_slice(&[3.0f32, 0.0]).unwrap();
    let out = wide.remainder(&float).unwrap().to_vec::<f32>().unwrap();
    assert_eq!(out[0], 0.0);
    assert!(out[1].is_nan());

    // Bool beside Bool has no integer quotient; half stays refused.
    let bools = Tensor::from_slice(&[Bool(1)]).unwrap();
    assert_eq!(
        bools.remainder(&bools).err().unwrap().kind(),
        ErrorKind::Dtype
    );

    // The operators: `%` and `%=` are the floor remainder.
    let left = Tensor::from_slice(&[-7i32, 7]).unwrap();
    let right = Tensor::from_slice(&[3i32, -3]).unwrap();
    assert_eq!((&left % &right).to_vec::<i32>().unwrap(), [2, -2]);

    let mut target = left.clone();
    target %= &right;
    assert_eq!(target.to_vec::<i32>().unwrap(), [2, -2]);
    assert_eq!(left.to_vec::<i32>().unwrap(), [-7, 7]);
}

mod bitwise;
mod shifts;
