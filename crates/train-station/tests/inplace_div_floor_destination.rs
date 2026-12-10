//! R03.03b04h: in-place `div_floor_` against LibTorch 2.14's `div_(other, "floor")` (native probe
//! `r03-03b04h-probe.cpp`, 450 permission cells). A real float or integer target follows
//! `canCast`: the quotient floors in the promoted dtype and converts once into the target (a wider
//! float rounds, a wider integer or Bool wraps); complex sources into those targets, float
//! sources into integer targets, and every source into a Bool or complex target are refused. The
//! shape is reported before the dtype or a zero divisor; a failed call keeps the target.
#![allow(clippy::min_ident_chars)]
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, ErrorKind, F16_DTYPE, F32_DTYPE,
    F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor, TensorError, U8_DTYPE, no_grad,
};

const FLOAT_TARGETS: [&Dtype; 4] = [&F32_DTYPE, &F64_DTYPE, &F16_DTYPE, &BF16_DTYPE];
const INTEGER_TARGETS: [&Dtype; 5] = [&I64_DTYPE, &I32_DTYPE, &I16_DTYPE, &I8_DTYPE, &U8_DTYPE];
const REAL_SOURCES: [&Dtype; 10] = [
    &F32_DTYPE,
    &F64_DTYPE,
    &F16_DTYPE,
    &BF16_DTYPE,
    &I64_DTYPE,
    &I32_DTYPE,
    &I16_DTYPE,
    &I8_DTYPE,
    &U8_DTYPE,
    &BOOL_DTYPE,
];
const COMPLEX_SOURCES: [&Dtype; 2] = [&C64_DTYPE, &C128_DTYPE];

fn converted(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape)
        .unwrap()
        .cast(dtype)
        .unwrap()
}

fn read(tensor: &Tensor) -> Vec<f64> {
    tensor.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap()
}

fn ones(shape: &[usize], dtype: &Dtype) -> Tensor {
    converted(&vec![1.0; shape.iter().product()], shape, dtype)
}

/// `value` rounded to `dtype` (ties to even), read back as an `f64`.
fn rounded(value: f64, dtype: &Dtype) -> f64 {
    read(&converted(&[value], &[1], dtype))[0]
}

fn index_of(error: &TensorError) -> usize {
    assert_eq!(error.kind(), ErrorKind::Execution, "{error}");
    let text = error.to_string();
    text.rsplit("index ")
        .next()
        .and_then(|tail| tail.trim().parse().ok())
        .unwrap_or_else(|| panic!("no index in `{text}`"))
}

/// The probe's matrix over the host dtypes, dimensioned and rank zero. A real float target accepts
/// every real source and floors in the promoted dtype; an integer target accepts only integer and
/// Bool sources; Bool and complex targets and every refused source keep the target's dtype and
/// values and report a dtype error.
#[test]
fn the_permission_matrix_matches_libtorch_can_cast() {
    let targets = FLOAT_TARGETS
        .into_iter()
        .chain(INTEGER_TARGETS)
        .chain([&BOOL_DTYPE, &C64_DTYPE]);
    for target_dtype in targets {
        let caps = target_dtype.caps();
        for source_dtype in REAL_SOURCES.into_iter().chain(COMPLEX_SOURCES) {
            for is_rank_zero in [false, true] {
                // A Bool target holds only 0 and 1 and an unsigned one no negative value; the
                // other dtypes check the floor of a negative quotient.
                let target_values = match target_dtype.identity() {
                    identity if identity == BOOL_DTYPE.identity() => [1.0; 6],
                    identity if identity == U8_DTYPE.identity() => [7.0, 7.0, 9.0, 10.0, 11.0, 1.0],
                    _ => [7.0, -7.0, 9.0, -10.0, 11.0, 1.0],
                };
                let mut target = converted(&target_values, &[2, 3], target_dtype);
                let is_bool = source_dtype.identity() == BOOL_DTYPE.identity();
                let source_values = match (is_rank_zero, is_bool) {
                    (true, false) => vec![2.0],
                    (true, true) => vec![1.0],
                    (false, false) => vec![2.0, 3.0, 4.0],
                    (false, true) => vec![1.0, 1.0, 1.0],
                };
                let shape = if is_rank_zero { vec![] } else { vec![3] };
                let source = converted(&source_values, &shape, source_dtype);
                let source_caps = source_dtype.caps();
                let label = format!(
                    "target {} source {} rank zero {is_rank_zero}",
                    target_dtype.name(),
                    source_dtype.name()
                );
                let is_accepted = (caps.real_float && !source_caps.complex)
                    || (caps.integer && (source_caps.integer || source_caps.boolean));
                let outcome = target.div_floor_(&source);
                assert_eq!(
                    target.dtype().identity(),
                    target_dtype.identity(),
                    "{label}"
                );
                if !is_accepted {
                    assert_eq!(
                        outcome.expect_err(&label).kind(),
                        ErrorKind::Dtype,
                        "{label}"
                    );
                    assert_eq!(
                        read(&target),
                        read(&converted(&target_values, &[2, 3], target_dtype)),
                        "{label}: target unchanged"
                    );
                    continue;
                }
                outcome.expect(&label);
                let wanted: Vec<f64> = target_values
                    .iter()
                    .enumerate()
                    .map(|(index, &value)| {
                        rounded(
                            (value / source_values[index % source_values.len()]).floor(),
                            target_dtype,
                        )
                    })
                    .collect();
                assert_eq!(read(&target), wanted, "{label}");
            }
        }
    }
}

/// The quotient floors in F64 before the one rounding into the F32 target: `3 / (1 + 2^-30)` is
/// just below 3 and floors to 2, `-3 / (1 + 2^-30)` floors to -3, and `2^24 / (1 + 2^-52)` floors
/// to 16777215 where an F64 source narrowed to F32 first would give 2^24.
#[test]
fn an_f64_source_floors_in_f64_before_it_rounds_into_an_f32_target() {
    let near_one = 1.0_f64 + 2.0_f64.powi(-30);
    let mut target = Tensor::from_slice(&[3.0_f32, -3.0, 16_777_216.0, -16_777_216.0]).unwrap();
    let divisor = 1.0_f64 + 2.0_f64.powi(-52);
    target
        .div_floor_(&Tensor::from_slice(&[near_one, near_one, divisor, divisor]).unwrap())
        .unwrap();
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [2.0, -3.0, 16_777_215.0, -16_777_216.0]
    );
}

/// An integral F64 quotient above the target's precision rounds once into the F32 target, a
/// quotient above its range becomes an infinity, and a tiny negative quotient floors to -1.
#[test]
fn an_f64_quotient_beyond_the_f32_precision_or_range_rounds_into_the_target() {
    let mut target =
        Tensor::from_slice(&[100.0_f32, f32::MAX, -f32::MAX, -1.0e-30, 1.0e-30]).unwrap();
    target
        .div_floor_(&Tensor::from_slice(&[1.0e-9_f64, 0.5, 0.5, 1.0e30, 1.0e30]).unwrap())
        .unwrap();
    let narrowed = (100.0_f64 / 1.0e-9).floor() as f32;
    assert_eq!(
        target.to_vec::<f32>().unwrap(),
        [narrowed, f32::INFINITY, f32::NEG_INFINITY, -1.0, 0.0]
    );
}

/// A zero divisor (either sign) is no float error: the quotient is `+-inf` or NaN, and an alias
/// made before the update keeps the previous snapshot.
#[test]
fn a_float_zero_divisor_publishes_the_ieee_quotient() {
    let numerators = [1.0_f64, -1.0, 0.0, 1.0];
    let divisors = [0.0_f64, 0.0, 0.0, -0.0];
    for target_dtype in FLOAT_TARGETS {
        for source_dtype in [&F32_DTYPE, &F64_DTYPE] {
            let mut target = converted(&numerators, &[4], target_dtype);
            let alias = target.clone();
            target
                .div_floor_(&converted(&divisors, &[4], source_dtype))
                .unwrap();
            let got = read(&target);
            let label = format!(
                "target {} source {}",
                target_dtype.name(),
                source_dtype.name()
            );
            assert_eq!(got[0], f64::INFINITY, "{label}");
            assert_eq!(got[1], f64::NEG_INFINITY, "{label}");
            assert!(got[2].is_nan(), "{label}");
            assert_eq!(got[3], f64::NEG_INFINITY, "{label}");
            assert_eq!(
                read(&alias),
                numerators,
                "{label}: alias keeps its snapshot"
            );
        }
    }
}

/// The handle never expands: a larger broadcast shape or a higher rank is a shape error and the
/// target keeps its value, for every float, integer, Bool and complex target.
#[test]
fn the_destination_never_expands() {
    let targets = FLOAT_TARGETS
        .into_iter()
        .chain(INTEGER_TARGETS)
        .chain([&BOOL_DTYPE, &C64_DTYPE]);
    for target_dtype in targets {
        let cases: [(&[usize], &[usize]); 3] = [(&[1, 3], &[2, 3]), (&[3], &[2, 3]), (&[], &[1])];
        for (target_shape, source_shape) in cases {
            let mut target = ones(target_shape, target_dtype);
            let source = ones(source_shape, target_dtype);
            let error = target
                .div_floor_(&source)
                .expect_err("an expanding in-place update");
            assert_eq!(error.kind(), ErrorKind::Shape, "{target_shape:?}");
            assert_eq!(target.shape(), target_shape);
            assert_eq!(read(&target), vec![1.0; target_shape.iter().product()]);
        }
    }
}

/// A view handle rebinds to the new value and the base keeps its old one (LibTorch writes
/// through; the snapshot ownership guarantee is preserved and recorded as a difference).
#[test]
fn a_view_rebinds_and_the_base_keeps_its_value() {
    for target_dtype in FLOAT_TARGETS.into_iter().chain(INTEGER_TARGETS) {
        let base = converted(&[10.0, 20.0, 30.0, 40.0], &[2, 2], target_dtype);
        let mut view = base.transpose(0, 1).unwrap();
        view.div_floor_(&converted(&[3.0; 4], &[2, 2], target_dtype))
            .unwrap();
        let label = target_dtype.name();
        assert_eq!(read(&base), [10.0, 20.0, 30.0, 40.0], "{label}");
        assert_eq!(
            read(&view.contiguous().unwrap()),
            [3.0, 10.0, 6.0, 13.0],
            "{label}"
        );
    }
}

/// A tracked leaf refuses the update while gradients record and accepts it under `no_grad`, as
/// LibTorch does; the refused call changes nothing.
#[test]
fn a_tracked_leaf_is_refused_unless_gradients_are_off() {
    let mut leaf = Tensor::from_slice(&[9.0_f32, -20.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let source = Tensor::from_slice(&[4.0_f64, 8.0]).unwrap();
    let error = leaf.div_floor_(&source).expect_err("a tracked leaf");
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [9.0, -20.0]);
    {
        let _guard = no_grad();
        leaf.div_floor_(&source).unwrap();
    }
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [2.0, -3.0]);
}

/// A refused dtype or a failed shape leaves the gradient state of a tracked non-leaf and its leaf
/// as it was: the later backward pass sees the original graph.
#[test]
fn a_failed_update_leaves_the_gradient_state_unchanged() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[1.0_f32, 2.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(3.0_f32)?)?;
    let complex = converted(&[1.0, 1.0], &[2], &C64_DTYPE);
    let wide = Tensor::from_slice(&[1.0_f64; 6])?.reshape(&[3, 2])?;
    assert_eq!(
        tracked.div_floor_(&complex).expect_err("complex").kind(),
        ErrorKind::Dtype
    );
    assert_eq!(
        tracked.div_floor_(&wide).expect_err("expansion").kind(),
        ErrorKind::Shape
    );
    tracked.sum()?.backward()?;
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [3.0, 3.0]
    );
    Ok(())
}

/// A widening in-place `div_floor_` of a tracked F32 value sends each source its present-zero
/// gradient in its own dtype (F32 for the target chain, F64 for the divisor), positive zero, and
/// the value is the floor (`14 / 4` is 3, `-18 / 5` is -4).
#[test]
fn a_widening_update_keeps_each_present_zero_gradient_in_its_own_dtype() -> Result<(), TensorError>
{
    let leaf = Tensor::from_slice(&[7.0_f32, -9.0])?.requires_grad(true)?;
    let wide = Tensor::from_slice(&[4.0_f64, 5.0])?.requires_grad(true)?;
    let mut tracked = leaf.mul(&Tensor::scalar(2.0_f32)?)?;
    tracked.div_floor_(&wide)?;
    assert_eq!(tracked.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(tracked.to_vec::<f32>()?, [3.0, -4.0]);
    tracked.sum()?.backward()?;

    let leaf_grad = leaf.grad().expect("leaf gradient");
    let wide_grad = wide.grad().expect("wide gradient");
    assert_eq!(leaf_grad.dtype().identity(), F32_DTYPE.identity());
    assert_eq!(wide_grad.dtype().identity(), F64_DTYPE.identity());
    let leaf_bits: Vec<u32> = leaf_grad
        .to_vec::<f32>()?
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let wide_bits: Vec<u64> = wide_grad
        .to_vec::<f64>()?
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(leaf_bits, [0, 0]);
    assert_eq!(wide_bits, [0, 0]);
    Ok(())
}

/// The value another operation saved is the one from before the in-place update: the handle
/// rebinds, so `y = w * c` still differentiates against the old `w`.
#[test]
fn a_saved_value_keeps_its_generation_across_an_update() -> Result<(), TensorError> {
    let leaf = Tensor::from_slice(&[2.0_f32, 5.0])?.requires_grad(true)?;
    let mut live = leaf.mul(&Tensor::scalar(1.0_f32)?)?;
    let factor = Tensor::from_slice(&[7.0_f32, 11.0])?.requires_grad(true)?;
    let product = live.mul(&factor)?;
    live.div_floor_(&Tensor::from_slice(&[100.0_f64, 100.0])?)?;
    assert_eq!(live.to_vec::<f32>()?, [0.0, 0.0]);
    product.sum()?.backward()?;
    assert_eq!(
        factor.grad().expect("factor gradient").to_vec::<f32>()?,
        [2.0, 5.0]
    );
    assert_eq!(
        leaf.grad().expect("leaf gradient").to_vec::<f32>()?,
        [7.0, 11.0]
    );
    Ok(())
}

/// The probe's value lines: a negative quotient floors toward minus infinity, a wider source
/// divides in its dtype and the result wraps into the target (`i8 -128 / -1` is `-128`,
/// `u8 200 / i8 -3` is `-67` as `i16`, which wraps to 189), a Bool source divides as 0 or 1 and a
/// rank-zero source broadcasts.
#[test]
fn an_integer_quotient_floors_in_the_promoted_dtype_and_wraps_into_the_target() {
    let mut wide_source = converted(&[6.0, 8.0, 10.0], &[3], &I32_DTYPE);
    wide_source
        .div_floor_(&converted(&[2.0, 3.0, 4.0], &[3], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&wide_source), [3.0, 2.0, 2.0]);
    assert_eq!(wide_source.dtype().identity(), I32_DTYPE.identity());

    let mut negatives = converted(&[7.0, -7.0, 7.0, -7.0, 0.0, -1.0, 1.0], &[7], &I32_DTYPE);
    negatives
        .div_floor_(&converted(
            &[2.0, 2.0, -2.0, -2.0, 5.0, 2.0, -2.0],
            &[7],
            &I64_DTYPE,
        ))
        .unwrap();
    assert_eq!(read(&negatives), [3.0, -4.0, -4.0, 3.0, 0.0, -1.0, -1.0]);

    let mut narrow = converted(&[-128.0, 127.0], &[2], &I8_DTYPE);
    narrow
        .div_floor_(&converted(&[-1.0, -1.0], &[2], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&narrow), [-128.0, -127.0]);

    let mut unsigned = converted(&[200.0, 7.0], &[2], &U8_DTYPE);
    unsigned
        .div_floor_(&converted(&[-3.0, -2.0], &[2], &I8_DTYPE))
        .unwrap();
    assert_eq!(read(&unsigned), [189.0, 252.0]);

    let mut from_bool = converted(&[5.0, 9.0], &[2], &I32_DTYPE);
    from_bool
        .div_floor_(&converted(&[1.0, 1.0], &[2], &BOOL_DTYPE))
        .unwrap();
    assert_eq!(read(&from_bool), [5.0, 9.0]);

    let mut broadcast = converted(&[9.0, -9.0, 10.0, -10.0], &[2, 2], &I16_DTYPE);
    broadcast
        .div_floor_(&converted(&[4.0], &[], &I64_DTYPE))
        .unwrap();
    assert_eq!(read(&broadcast), [2.0, -3.0, 2.0, -3.0]);
    assert_eq!(broadcast.shape(), [2, 2]);
}

/// The probe's `timing` lines: the broadcast is inferred before the cast and before the zero
/// divisor, so a source that does not broadcast or would expand the target reports the shape
/// whatever its dtype or values; a fitting shape reports the cast, the Bool refusal or the zero
/// divisor. Out of place, two Bools that do not broadcast also report the shape.
#[test]
fn the_shape_is_reported_before_the_cast_and_the_zero_divisor() {
    for target_dtype in [&I32_DTYPE, &U8_DTYPE, &BOOL_DTYPE, &F32_DTYPE, &C64_DTYPE] {
        for source_dtype in [&I32_DTYPE, &I64_DTYPE, &BOOL_DTYPE, &F32_DTYPE, &C64_DTYPE] {
            let label = format!("{} / {}", target_dtype.name(), source_dtype.name());
            let mut target = ones(&[2], target_dtype);
            for shape in [&[3][..], &[2, 2][..]] {
                let error = target.div_floor_(&ones(shape, source_dtype));
                assert_eq!(error.unwrap_err().kind(), ErrorKind::Shape, "{label}");
            }
            assert_eq!(read(&target), [1.0, 1.0], "{label}");
        }
    }
    let zeros = converted(&[0.0; 4], &[2, 2], &I64_DTYPE);
    let zero_error = ones(&[2], &I32_DTYPE).div_floor_(&zeros).unwrap_err();
    assert_eq!(zero_error.kind(), ErrorKind::Shape);
    let refused = ones(&[2], &I32_DTYPE)
        .div_floor_(&ones(&[2], &F32_DTYPE))
        .unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::Dtype);
    let bool_kernel = ones(&[2], &BOOL_DTYPE)
        .div_floor_(&ones(&[2], &BOOL_DTYPE))
        .unwrap_err();
    assert_eq!(bool_kernel.kind(), ErrorKind::Dtype);
    let mut matrix = ones(&[2, 2], &I32_DTYPE);
    let by_zero = matrix
        .div_floor_(&converted(&[0.0, 0.0], &[2], &I32_DTYPE))
        .unwrap_err();
    assert_eq!(index_of(&by_zero), 0);
}

/// An integer zero divisor fails at evaluation with the lowest logical index; the in-place target
/// keeps its handle, dtype and values (LibTorch has already written the earlier elements,
/// `[6, 8, 10] / [2, 0, 2]` leaves `[3, 8, 10]`: the snapshot guarantee is kept), the error
/// repeats and the handle stays usable. `MIN / -1` is the approved `MIN`, also through a wider
/// source that wraps back.
#[test]
fn a_failed_in_place_quotient_leaves_the_target_unchanged() {
    for divisor_dtype in [&I32_DTYPE, &I64_DTYPE, &I8_DTYPE] {
        let mut target = converted(&[6.0, 8.0, 10.0, 12.0], &[4], &I32_DTYPE);
        let alias = target.clone();
        let divisor = converted(&[2.0, 0.0, 2.0, 0.0], &[4], divisor_dtype);
        for _ in 0..2 {
            let error = target.div_floor_(&divisor).unwrap_err();
            assert_eq!(index_of(&error), 1, "{}", divisor_dtype.name());
            assert_eq!(read(&target), [6.0, 8.0, 10.0, 12.0]);
            assert_eq!(read(&alias), [6.0, 8.0, 10.0, 12.0]);
        }
        target
            .div_floor_(&converted(&[2.0; 4], &[4], divisor_dtype))
            .unwrap();
        assert_eq!(read(&target), [3.0, 4.0, 5.0, 6.0]);
        assert_eq!(read(&alias), [6.0, 8.0, 10.0, 12.0]);
    }
    let minimum = f64::from(i32::MIN);
    for divisor_dtype in [&I32_DTYPE, &I64_DTYPE] {
        let mut target = converted(&[minimum, 5.0], &[2], &I32_DTYPE);
        target
            .div_floor_(&converted(&[-1.0, 1.0], &[2], divisor_dtype))
            .unwrap();
        assert_eq!(read(&target), [minimum, 5.0], "{}", divisor_dtype.name());
    }
}

/// The probe's value lines: floor for every sign pair, an exact 64-bit quotient (no float
/// intermediate), rank nine and the four empty shapes of an in-place update (an empty divisor
/// needs no nonzero element).
#[test]
fn values_shapes_and_empty_results_match_the_probe() {
    let mut small = converted(&[-128.0, 127.0, -127.0, 100.0, -100.0], &[5], &I8_DTYPE);
    small
        .div_floor_(&converted(&[3.0, -3.0, -1.0, 7.0, 7.0], &[5], &I8_DTYPE))
        .unwrap();
    assert_eq!(read(&small), [-43.0, -43.0, 127.0, 14.0, -15.0]);

    let mut exact = Tensor::from_slice(&[
        9_007_199_254_740_993_i64,
        -9_007_199_254_740_993,
        16_777_217,
    ])
    .unwrap();
    exact
        .div_floor_(&Tensor::from_slice(&[2_i64, 2, 1]).unwrap())
        .unwrap();
    assert_eq!(
        exact.to_vec::<i64>().unwrap(),
        [4_503_599_627_370_496, -4_503_599_627_370_497, 16_777_217]
    );

    let mut rank9 = ones(&[2, 2, 3, 1, 2, 1, 1, 1, 3], &F32_DTYPE);
    rank9
        .div_floor_(&ones(&[1, 2, 1, 1, 2, 1, 1, 1, 3], &F64_DTYPE))
        .unwrap();
    assert_eq!((rank9.rank(), rank9.numel()), (9, 72));
    assert_eq!(rank9.dtype().identity(), F32_DTYPE.identity());

    let mut empty_integer = ones(&[0], &I32_DTYPE);
    let empty_divisor = converted(&[], &[0], &I64_DTYPE);
    empty_integer.div_floor_(&empty_divisor).unwrap();
    let mut empty_float = ones(&[0], &F32_DTYPE);
    empty_float.div_floor_(&ones(&[1], &F32_DTYPE)).unwrap();
    assert_eq!((empty_integer.numel(), empty_float.numel()), (0, 0));
    let error = ones(&[1], &F32_DTYPE)
        .div_floor_(&ones(&[0], &F32_DTYPE))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Shape);
}
