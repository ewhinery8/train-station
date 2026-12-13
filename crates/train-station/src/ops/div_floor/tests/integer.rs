//! Exact integer/public snapshot contracts and mixed floating requested gradients.

use crate::ops::{DivFloor, shared::tests::test_support::team_limit};
use crate::{BackwardOptions, Bool, ErrorKind, Tensor};

#[test]
fn every_integer_width_has_exact_floor_signs_extremes_and_wrapped_minimum() {
    macro_rules! signed {
        ($($element:ty),*) => {$({
            let left = Tensor::from_slice(&[7 as $element, -7, 7, -7, 6, -6, 0, <$element>::MIN, <$element>::MAX]).unwrap();
            let right = Tensor::from_slice(&[3 as $element, 3, -3, -3, 3, -3, -5, -1, 1]).unwrap();
            let expected = [2 as $element, -3, -3, 2, 2, 2, 0, <$element>::MIN, <$element>::MAX];
            assert_eq!(left.div_floor(&right).unwrap().to_vec::<$element>().unwrap(), expected);
            assert_eq!(left.apply_inputs(DivFloor, &[&right]).unwrap().to_vec::<$element>().unwrap(), expected);
            let mut minimum = Tensor::from_slice(&[<$element>::MIN]).unwrap();
            let alias = minimum.clone();
            minimum.div_floor_(&Tensor::from_slice(&[-1 as $element]).unwrap()).unwrap();
            assert_eq!(minimum.to_vec::<$element>().unwrap(), [<$element>::MIN]);
            assert_eq!(alias.to_vec::<$element>().unwrap(), [<$element>::MIN]);
        })*};
    }

    signed!(i8, i16, i32, i64, i128);

    macro_rules! unsigned {
        ($($element:ty),*) => {$({
            let left = Tensor::from_slice(&[7 as $element, 0, <$element>::MAX]).unwrap();
            let right = Tensor::from_slice(&[3 as $element, 5, 1]).unwrap();
            assert_eq!(left.div_floor(&right).unwrap().to_vec::<$element>().unwrap(), [2 as $element, 0, <$element>::MAX]);
        })*};
    }

    unsigned!(u8, u16, u32, u64, u128);

    let integer = Tensor::from_slice(&[9_007_199_254_740_993i64]).unwrap();
    assert_eq!(
        integer
            .div_floor(&Tensor::scalar(1i64).unwrap())
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [9_007_199_254_740_993]
    );
}

#[test]
fn integer_views_empty_broadcasts_high_rank_and_snapshot_failure_preserve_state() {
    let base = Tensor::from_slice(&[99i64, 7, -7, 9, -9, 99]).unwrap();
    let view = base
        .slice(0, crate::SliceRange::new(1, 5))
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let right = Tensor::from_slice(&[2i64, -2]).unwrap();

    assert_eq!(
        view.div_floor(&right).unwrap().to_vec::<i64>().unwrap(),
        [3, -5, -4, 4]
    );

    let repeated = Tensor::scalar(-7i64)
        .unwrap()
        .expand(&[1, 1, 1, 1, 1, 2, 3])
        .unwrap();
    assert_eq!(
        repeated
            .div_floor(&Tensor::scalar(3i64).unwrap())
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [-3; 6]
    );

    let empty = Tensor::from_iter([] as [i64; 0], &[0, 3]).unwrap();
    assert_eq!(
        empty
            .div_floor(&Tensor::from_iter([0i64; 3], &[1, 3]).unwrap())
            .unwrap()
            .shape(),
        [0, 3]
    );

    let mut target = view.clone();
    let alias = target.clone();
    for divisor in [
        Tensor::from_slice(&[2i64, 0]).unwrap(),
        Tensor::from_slice(&[2i64; 3]).unwrap(),
    ] {
        assert!(target.div_floor_(&divisor).is_err());
        assert!(std::rc::Rc::ptr_eq(target.value(), alias.value()));
        assert_eq!(target.to_vec::<i64>().unwrap(), [7, 9, -7, -9]);
        assert_eq!(alias.to_vec::<i64>().unwrap(), [7, 9, -7, -9]);
    }

    target.div_floor_(&right).unwrap();
    assert_eq!(target.to_vec::<i64>().unwrap(), [3, -5, -4, 4]);
    assert_eq!(base.to_vec::<i64>().unwrap(), [99, 7, -7, 9, -9, 99]);

    let mut scalar = Tensor::scalar(7i32).unwrap();
    assert_eq!(
        scalar
            .div_floor_(&Tensor::from_slice(&[2i32; 2]).unwrap())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        scalar
            .div_floor_(&Tensor::from_slice(&[2i64]).unwrap())
            .err()
            .unwrap()
            .kind(),
        // The dimensioned divisor would expand the scalar target, and the shape is reported
        // before the cast (b04h).
        ErrorKind::Shape
    );
    assert_eq!(scalar.to_vec::<i32>().unwrap(), [7]);

    // A wider integer divisor that fits is accepted and wraps into the target (`canCast`).
    scalar.div_floor_(&Tensor::scalar(2i64).unwrap()).unwrap();
    assert_eq!(scalar.to_vec::<i32>().unwrap(), [3]);
}

#[test]
fn mixed_integer_rank_rules_and_bool_boundaries_preserve_typed_exactness() {
    let narrow = Tensor::from_slice(&[-7i8, 7]).unwrap();
    let wide = Tensor::from_slice(&[3i64, -3]).unwrap();
    assert_eq!(
        narrow.div_floor(&wide).unwrap().to_vec::<i64>().unwrap(),
        [-3, -3]
    );
    assert_eq!(
        narrow
            .div_floor(&Tensor::scalar(3i64).unwrap())
            .unwrap()
            .to_vec::<i8>()
            .unwrap(),
        [-3, 2]
    );
    assert_eq!(
        Tensor::scalar(-7i64)
            .unwrap()
            .div_floor(&Tensor::from_slice(&[3i8]).unwrap())
            .unwrap()
            .to_vec::<i8>()
            .unwrap(),
        [-3]
    );
    assert_eq!(
        narrow
            .apply_inputs(DivFloor, &[&wide])
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [-3, -3]
    );

    let bools = Tensor::from_slice(&[Bool(1)]).unwrap();
    assert_eq!(
        bools.div_floor(&bools).err().unwrap().kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        bools
            .div_floor(&Tensor::from_slice(&[2i8]).unwrap())
            .unwrap()
            .to_vec::<i16>()
            .unwrap(),
        [0]
    );
    assert_eq!(
        Tensor::from_slice(&[1u128])
            .unwrap()
            .div_floor(&Tensor::from_slice(&[2i128]).unwrap())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn mixed_floating_zero_gradients_keep_each_original_input_and_ignore_nonfinite_seeds() {
    for integer_is_left in [false, true] {
        for float_is_scalar in [false, true] {
            let integer = Tensor::from_slice(&[-7i64, 7]).unwrap();
            let float = Tensor::from_iter(
                [2f64; 2]
                    .into_iter()
                    .take(if float_is_scalar { 1 } else { 2 }),
                if float_is_scalar { &[] } else { &[2] },
            )
            .unwrap()
            .requires_grad(true)
            .unwrap();
            let output = if integer_is_left {
                integer.div_floor(&float)
            } else {
                float.div_floor(&integer)
            }
            .unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(Tensor::from_slice(&[f64::NAN, f64::INFINITY]).unwrap()),
                    ..Default::default()
                })
                .unwrap();

            let gradient = float.grad().unwrap();
            assert_eq!(gradient.shape(), float.shape());
            assert_eq!(gradient.dtype(), float.dtype());
            assert!(
                gradient
                    .to_vec::<f64>()
                    .unwrap()
                    .iter()
                    .all(|value| value.to_bits() == 0)
            );
            assert!(integer.grad().is_none());
        }
    }

    let mut leaf = Tensor::from_slice(&[7f32, -7.])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    leaf.square().unwrap().sum().unwrap().backward().unwrap();
    let gradient = leaf.grad().unwrap().to_vec::<f32>().unwrap();

    assert_eq!(
        leaf.div_floor_(&Tensor::scalar(2i32).unwrap())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Gradient
    );
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), gradient);

    let _guard = crate::no_grad();
    let generation = |tensor: &Tensor| match tensor.track() {
        Some(crate::gradtrack::TrackRef::Leaf { generation, .. }) => *generation,
        _ => panic!("tracked leaf"),
    };
    let before = generation(&leaf);
    let alias = leaf.clone();

    assert_eq!(
        leaf.div_floor_(&Tensor::from_slice(&[2i32; 3]).unwrap())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );

    assert_eq!(generation(&leaf), before);
    assert!(std::rc::Rc::ptr_eq(leaf.value(), alias.value()));
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), gradient);

    leaf.div_floor_(&Tensor::scalar(2i32).unwrap()).unwrap();
    assert!(generation(&leaf) > before);
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), gradient);
}

#[test]
fn mixed_floor_saves_only_metadata_and_releases_operand_payloads_after_realization() {
    use std::rc::Rc;

    for integer_is_left in [false, true] {
        let integer = Tensor::from_slice(&[7i64, -7]).unwrap();
        let float = Tensor::from_slice(&[2f64, 3.])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let weak_integer = Rc::downgrade(integer.value());
        let weak_float = Rc::downgrade(float.value());
        let output = if integer_is_left {
            integer.div_floor(&float)
        } else {
            float.div_floor(&integer)
        }
        .unwrap();
        output.eval().unwrap();

        match output.track() {
            Some(crate::gradtrack::TrackRef::Node { node, .. }) => {
                assert_eq!(node.saved_payload_bytes(), 0)
            }
            _ => panic!("recorded zero derivative"),
        }

        drop(integer);
        drop(float);
        assert!(weak_integer.upgrade().is_none());
        assert!(weak_float.upgrade().is_none());

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::from_slice(&[f64::NAN, f64::INFINITY]).unwrap()),
                ..Default::default()
            })
            .unwrap();
    }
}

#[test]
fn forced_integer_serial_and_teams_agree_on_values_minimum_and_lowest_failure() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuExecutionOptions;
    use crate::{BuiltinCpuProvider, Runtime};

    let count = 300_003;
    let values: Vec<i32> = (0..count)
        .map(|index| {
            if index == count - 1 {
                i32::MIN
            } else {
                [7, -7, 6, -6][index % 4]
            }
        })
        .collect();
    let divisors: Vec<i32> = (0..count)
        .map(|index| {
            if index == count - 1 {
                -1
            } else {
                [3, 3, -3, -3][index % 4]
            }
        })
        .collect();
    let expected: Vec<i32> = (0..count)
        .map(|index| {
            if index == count - 1 {
                i32::MIN
            } else {
                [2, -3, -2, 2][index % 4]
            }
        })
        .collect();

    for workers in 1..=if cfg!(feature = "parallel") { 4 } else { 1 } {
        if workers == 3 || workers > team_limit() {
            continue;
        }
        let schedule = match workers {
            1 => "serial-scalar-cleanup",
            2 => "team2-scalar-cleanup",
            _ => "team4-scalar-cleanup",
        };

        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
            .dispatch_trace_limit(4)
            .dispatch_mode(DispatchMode::force_schedule(
                ("div_floor_int_cpu_portable", "1.0.0"),
                (schedule, workers),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        // Construct inside this runtime; entering it around tensors from a different runtime
        // would not exercise its forced dispatch.
        runtime.enter(|| {
            let left = Tensor::from_slice(&values).unwrap();
            let right = Tensor::from_slice(&divisors).unwrap();
            assert_eq!(
                left.div_floor(&right).unwrap().to_vec::<i32>().unwrap(),
                expected
            );

            let path = runtime.selected_paths()[0];
            assert_eq!(path.name, "div_floor_int_cpu_portable");
            assert_eq!(path.workers(), workers);
            assert_eq!(path.configuration().name(), schedule);

            let mut invalid = divisors.clone();
            invalid[200_000] = 0;
            invalid[count - 1] = 0;
            let divisor = Tensor::from_slice(&invalid).unwrap();
            let error = left
                .div_floor(&divisor)
                .unwrap()
                .to_vec::<i32>()
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Execution);
            assert!(error.message().ends_with("index 200000"));
            assert_eq!(left.to_vec::<i32>().unwrap(), values);
            assert_eq!(divisor.to_vec::<i32>().unwrap(), invalid);

            assert_eq!(
                left.div_floor(&right).unwrap().to_vec::<i32>().unwrap(),
                expected
            );
        });
    }
}

fn truncating_floor(left: i128, right: i128, minimum: i128) -> i128 {
    if left == minimum && right == -1 {
        return left;
    }

    let quotient = left / right;
    let remainder = left % right;
    if (left < 0) != (right < 0) && remainder != 0 {
        quotient - 1
    } else {
        quotient
    }
}

#[test]
fn the_floor_quotient_matches_one_truncating_division() {
    macro_rules! pairs {
        ($element:ty, $values:expr) => {{
            let values: Vec<$element> = $values.into_iter().collect();
            let minimum = <$element>::MIN as i128;
            let mut dividends = Vec::new();
            let mut divisors = Vec::new();
            let mut expected = Vec::new();
            for &dividend in &values {
                for &divisor in &values {
                    if divisor == 0 {
                        continue;
                    }
                    dividends.push(dividend);
                    divisors.push(divisor);
                    expected
                        .push(truncating_floor(dividend as i128, divisor as i128, minimum)
                            as $element);
                }
            }
            let left = Tensor::from_slice(&dividends).unwrap();
            let right = Tensor::from_slice(&divisors).unwrap();
            assert_eq!(
                left.div_floor(&right)
                    .unwrap()
                    .to_vec::<$element>()
                    .unwrap(),
                expected
            );
        }};
    }

    pairs!(i8, i8::MIN..=i8::MAX);
    pairs!(u8, u8::MIN..=u8::MAX);

    let mut sixteen = Vec::new();
    let mut value = i16::MIN;
    loop {
        sixteen.push(value);
        if value > i16::MAX - 257 {
            break;
        }
        value += 257;
    }
    sixteen.extend([i16::MIN, -1, 0, 1, i16::MAX]);
    pairs!(i16, sixteen);

    let mut unsigned_sixteen = Vec::new();
    let mut unsigned = 0u16;
    loop {
        unsigned_sixteen.push(unsigned);
        if unsigned > u16::MAX - 257 {
            break;
        }
        unsigned += 257;
    }
    unsigned_sixteen.push(u16::MAX);
    pairs!(u16, unsigned_sixteen);

    pairs!(
        i64,
        [
            i64::MIN,
            i64::MIN + 1,
            -3,
            -2,
            -1,
            1,
            2,
            3,
            i64::MAX - 1,
            i64::MAX,
        ]
    );
    pairs!(
        i128,
        [
            i128::MIN,
            i128::MIN + 1,
            -3,
            -1,
            1,
            2,
            3,
            i128::MAX - 1,
            i128::MAX,
        ]
    );
}
