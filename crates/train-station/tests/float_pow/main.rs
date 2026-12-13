//! `pow`, `pow_scalar` and `pow_` against LibTorch 2.14 (`pow.Tensor_Tensor`,
//! `pow.Tensor_Scalar`, `pow_.Tensor`) at the public contract. The tables are the F32 bit
//! patterns of the native probe over the base x exponent special-value
//! grid (the infinities, NaN, both zeros, negative bases at integer and non-integer exponents):
//! the power, the base and exponent gradients at a finite, a zero, an infinite and a NaN seed,
//! and each requested-slot demand. Also here are a result of rank nine, the empty shapes, the
//! refused broadcast and dtype, the in-place state rules (a refused update leaves the handle and
//! its graph whole, an exponent never expands the target, a tracked leaf is refused) and the
//! forced scalar forward tier at one and four workers. A finite power or gradient must agree
//! within a few ULP; zeros, infinities and NaN classes agree exactly, including the zero's sign.
#![allow(clippy::min_ident_chars)]
mod in_place;
mod scalar_f64;
mod tables;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BackwardOptions, BuiltinCpuProvider, ErrorKind, F64_DTYPE, Runtime, Tensor};

use tables::{
    BASES, EXPONENTS, RANK_NINE_BASE_GRAD, RANK_NINE_EXPONENT_GRAD, RANK_NINE_SCALAR_GRAD,
    RANK_NINE_SCALAR_VALUE, RANK_NINE_VALUE, SCALAR_EXPONENTS, SCALAR_GRAD_0, SCALAR_GRAD_1,
    SCALAR_GRAD_2, SCALAR_GRAD_3, SCALAR_VALUE, SEEDS, TENSOR_BASE_GRAD_0, TENSOR_BASE_GRAD_1,
    TENSOR_BASE_GRAD_2, TENSOR_BASE_GRAD_3, TENSOR_EXPONENT_GRAD_0, TENSOR_EXPONENT_GRAD_1,
    TENSOR_EXPONENT_GRAD_2, TENSOR_EXPONENT_GRAD_3, TENSOR_VALUE,
};

const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

/// The ULP distance a finite power or gradient may differ from LibTorch's.
const ULPS: u32 = 3;

/// The ULP distance between two finite floats of the same sign.
fn ulps(actual: f32, wanted: f32) -> u32 {
    actual.to_bits().abs_diff(wanted.to_bits())
}

/// `actual` agrees with the LibTorch word: NaN with NaN, an infinity or a zero bit for bit, a
/// finite value within `limit` ULP and of the same sign.
fn agrees(actual: f32, word: u32, limit: u32) -> bool {
    let wanted = f32::from_bits(word);
    if wanted.is_nan() {
        return actual.is_nan();
    }
    if wanted.is_infinite() || wanted == 0.0 {
        return actual.to_bits() == word;
    }

    actual.is_sign_negative() == wanted.is_sign_negative()
        && actual.is_finite()
        && ulps(actual, wanted) <= limit
}

fn assert_agrees(label: &str, actual: &[f32], wanted: &[u32]) {
    assert_eq!(actual.len(), wanted.len(), "{label}: length");

    let wrong: Vec<String> = actual
        .iter()
        .zip(wanted)
        .enumerate()
        .filter(|&(_, (&got, &word))| !agrees(got, word, ULPS))
        .map(|(index, (&got, &word))| {
            format!(
                "[{index}] {got:?} ({:#010x}) vs {:?} ({word:#010x})",
                got.to_bits(),
                f32::from_bits(word)
            )
        })
        .collect();

    assert!(
        wrong.is_empty(),
        "{label}: {} differ from LibTorch: {}",
        wrong.len(),
        wrong.join("; ")
    );
}

fn tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_slice(values).unwrap().reshape(shape).unwrap()
}

fn tracked(values: &[f32], shape: &[usize]) -> Tensor {
    tensor(values, shape).requires_grad(true).unwrap()
}

fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(tensor(seed, output.shape()))
                .with_retain(false),
        )
        .unwrap();
}

fn grad(tensor: &Tensor) -> Vec<f32> {
    tensor.grad().expect("gradient").to_vec::<f32>().unwrap()
}

/// The flattened base-major grid of every base against every exponent.
fn grid() -> (Vec<f32>, Vec<f32>) {
    let mut bases = Vec::new();
    let mut exponents = Vec::new();

    for &base in BASES {
        for &exponent in EXPONENTS {
            bases.push(f32::from_bits(base));
            exponents.push(f32::from_bits(exponent));
        }
    }

    (bases, exponents)
}

fn tensor_references() -> [(&'static [u32], &'static [u32]); 4] {
    [
        (TENSOR_BASE_GRAD_0, TENSOR_EXPONENT_GRAD_0),
        (TENSOR_BASE_GRAD_1, TENSOR_EXPONENT_GRAD_1),
        (TENSOR_BASE_GRAD_2, TENSOR_EXPONENT_GRAD_2),
        (TENSOR_BASE_GRAD_3, TENSOR_EXPONENT_GRAD_3),
    ]
}

/// Check the grid power and every seeded gradient at every demand against LibTorch.
fn check_tensor_grid() {
    let (bases, exponents) = grid();
    let count = bases.len();

    for (&seed_word, (base_reference, exponent_reference)) in SEEDS.iter().zip(tensor_references())
    {
        let seed = vec![f32::from_bits(seed_word); count];
        let label = format!("seed {:?}", f32::from_bits(seed_word));

        // Both slots requested.
        let base = tracked(&bases, &[count]);
        let exponent = tracked(&exponents, &[count]);
        let output = base.pow(&exponent).unwrap();
        assert_agrees(
            &format!("{label} value"),
            &output.to_vec::<f32>().unwrap(),
            TENSOR_VALUE,
        );

        backward(&output, &seed);
        assert_agrees(&format!("{label} base"), &grad(&base), base_reference);
        assert_agrees(
            &format!("{label} exponent"),
            &grad(&exponent),
            exponent_reference,
        );

        // Only the base requested: the exponent slot is never produced.
        let base = tracked(&bases, &[count]);
        let constant = tensor(&exponents, &[count]);
        backward(&base.pow(&constant).unwrap(), &seed);
        assert_agrees(&format!("{label} base only"), &grad(&base), base_reference);
        assert!(
            constant.grad().is_none(),
            "{label}: constant exponent has a gradient"
        );

        // Only the exponent requested.
        let constant = tensor(&bases, &[count]);
        let exponent = tracked(&exponents, &[count]);
        backward(&constant.pow(&exponent).unwrap(), &seed);
        assert_agrees(
            &format!("{label} exponent only"),
            &grad(&exponent),
            exponent_reference,
        );
        assert!(
            constant.grad().is_none(),
            "{label}: constant base has a gradient"
        );
    }
}

/// The 165 base x exponent powers and every seeded gradient (a finite, a zero, an infinite and a
/// NaN seed) at the demand of both slots, only the base and only the exponent.
#[test]
fn tensor_grid_matches_libtorch_at_every_seed_and_demand() {
    check_tensor_grid();
}

/// `pow(x, s)` for 18 scalar exponents over the 11 bases with the four seeds: the power, and the
/// base gradient `where(s == 0, 0, seed * s * pow(x, s - 1))` including NaN, zero and infinite
/// seeds against a zero exponent.
#[test]
fn scalar_grid_matches_libtorch_at_every_seed() {
    let bases: Vec<f32> = BASES.iter().map(|&word| f32::from_bits(word)).collect();
    let references = [SCALAR_GRAD_0, SCALAR_GRAD_1, SCALAR_GRAD_2, SCALAR_GRAD_3];
    for (row, &exponent_word) in SCALAR_EXPONENTS.iter().enumerate() {
        let exponent = f32::from_bits(exponent_word);
        let range = row * bases.len()..(row + 1) * bases.len();

        for (&seed_word, reference) in SEEDS.iter().zip(references) {
            let label = format!("exponent {exponent:?} seed {:?}", f32::from_bits(seed_word));
            let base = tracked(&bases, &[bases.len()]);
            let output = base.pow_scalar(exponent).unwrap();

            assert_agrees(
                &format!("{label} value"),
                &output.to_vec::<f32>().unwrap(),
                &SCALAR_VALUE[range.clone()],
            );

            backward(&output, &vec![f32::from_bits(seed_word); bases.len()]);
            assert_agrees(
                &format!("{label} gradient"),
                &grad(&base),
                &reference[range.clone()],
            );
        }
    }
}

/// Rank nine: `[2,1,3,1,2,1,1,1,1]` against `[1,2,1,1,2,1,1,1,3]` reduces a signed nonuniform
/// seed onto both operands (the reduction order differs, so the sums agree to a relative 1e-5),
/// and the tensor-scalar form keeps the rank.
#[test]
fn rank_nine_broadcast_reduces_both_seeded_slots() {
    let left: Vec<f32> = (0..12).map(|index| 0.5 + 0.25 * index as f32).collect();
    let right: Vec<f32> = (0..12).map(|index| [2.0, -1.0, 1.5][index % 3]).collect();
    let seed: Vec<f32> = (0..72)
        .map(|index| {
            let sign = if index % 2 == 1 { -1.0 } else { 1.0 };
            sign * (0.25 + 0.125 * (index % 7) as f32)
        })
        .collect();

    let base = tracked(&left, &LEFT_SHAPE);
    let exponent = tracked(&right, &RIGHT_SHAPE);
    let output = base.pow(&exponent).unwrap();
    assert_eq!(output.shape(), RESULT_SHAPE);
    assert_agrees("value", &output.to_vec::<f32>().unwrap(), RANK_NINE_VALUE);

    backward(&output, &seed);
    assert_eq!(base.grad().unwrap().shape(), LEFT_SHAPE);
    assert_eq!(exponent.grad().unwrap().shape(), RIGHT_SHAPE);

    for (label, actual, wanted) in [
        ("base gradient", grad(&base), RANK_NINE_BASE_GRAD),
        (
            "exponent gradient",
            grad(&exponent),
            RANK_NINE_EXPONENT_GRAD,
        ),
    ] {
        for (index, (&got, &word)) in actual.iter().zip(wanted).enumerate() {
            let reference = f32::from_bits(word);
            assert!(
                (got - reference).abs() <= 1.0e-5 * reference.abs().max(1.0e-3),
                "{label}[{index}]: {got} vs LibTorch {reference}"
            );
        }
    }

    let scalar_base = tracked(&left, &LEFT_SHAPE);
    let scalar = scalar_base.pow_scalar(1.5).unwrap();
    assert_eq!(scalar.shape(), LEFT_SHAPE);
    assert_agrees(
        "scalar value",
        &scalar.to_vec::<f32>().unwrap(),
        RANK_NINE_SCALAR_VALUE,
    );

    backward(&scalar, &[1.0; 12]);
    assert_agrees(
        "scalar gradient",
        &grad(&scalar_base),
        RANK_NINE_SCALAR_GRAD,
    );
}

/// The empty shapes LibTorch broadcasts: results and gradients keep the operand shapes, a
/// reduction over an empty broadcast is a zero, and the tensor-scalar form keeps the shape.
#[test]
fn empty_shapes_broadcast_with_zero_reductions() {
    let cases: [(&[usize], &[usize], &[usize]); 6] = [
        (&[0], &[0], &[0]),
        (&[0], &[1], &[0]),
        (&[1], &[0], &[0]),
        (&[2, 0], &[1], &[2, 0]),
        (&[2, 0, 3], &[2, 1, 3], &[2, 0, 3]),
        (&[3, 1], &[1, 0], &[3, 0]),
    ];

    for (left, right, result) in cases {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let base = tracked(&vec![1.0; count(left)], left);
        let exponent = tracked(&vec![2.0; count(right)], right);

        let output = base.pow(&exponent).unwrap();
        assert_eq!(output.shape(), result, "{left:?} ^ {right:?}");
        assert_eq!(output.to_vec::<f32>().unwrap().len(), 0);

        output.sum().unwrap().backward().unwrap();

        assert_eq!(
            base.grad().unwrap().shape(),
            left,
            "{left:?} ^ {right:?}: base"
        );
        assert_eq!(
            exponent.grad().unwrap().shape(),
            right,
            "{left:?} ^ {right:?}: exponent"
        );
        assert!(grad(&base).iter().all(|&value| value.to_bits() == 0));
        assert!(grad(&exponent).iter().all(|&value| value.to_bits() == 0));
    }

    let base = tracked(&[], &[0, 3]);
    let output = base.pow_scalar(3.0).unwrap();
    assert_eq!(output.shape(), [0, 3]);
    output.sum().unwrap().backward().unwrap();
    assert_eq!(base.grad().unwrap().shape(), [0, 3]);
}

/// A broadcast that does not exist is a shape error for the power and the in-place update, which
/// then leaves the handle as it was; LibTorch refuses each pair too.
#[test]
fn invalid_and_expanding_broadcasts_are_shape_errors() {
    let pairs: [(&[usize], &[usize]); 3] = [(&[2], &[3]), (&[2, 3], &[3, 2]), (&[0], &[2])];

    for (left, right) in pairs {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let base = tensor(&vec![2.0; count(left)], left);
        let exponent = tensor(&vec![2.0; count(right)], right);
        assert_eq!(
            base.pow(&exponent).expect_err("pair").kind(),
            ErrorKind::Shape
        );
    }

    // In-place: LibTorch's "output with shape ... doesn't match the broadcast shape" cases.
    let expanding: [(&[usize], &[usize]); 6] = [
        (&[3], &[2, 3]),
        (&[1], &[3]),
        (&[3], &[2]),
        (&[], &[1]),
        (&[1], &[0]),
        (&[1], &[1, 1]),
    ];

    for (left, right) in expanding {
        let count = |shape: &[usize]| shape.iter().product::<usize>();
        let mut target = tensor(&vec![2.0; count(left)], left);
        let exponent = tensor(&vec![3.0; count(right)], right);
        assert_eq!(
            target.pow_(&exponent).expect_err("expansion").kind(),
            ErrorKind::Shape,
            "{left:?} ^= {right:?}"
        );
        assert_eq!(target.shape(), left);
        assert!(
            target
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&value| value == 2.0)
        );
    }
}

/// Mixed pairs promote; in-place power casts within a category and preserves a refused target.
#[test]
fn mixed_dtypes_promote_and_refused_updates_leave_the_handle_whole() {
    let single = Tensor::from_slice(&[2.0_f32, 3.0]).unwrap();
    let wide = Tensor::from_slice(&[2.0_f64, 3.0]).unwrap();
    let integer = Tensor::from_slice(&[2_i32, 3]).unwrap();

    assert_eq!(
        wide.pow(&wide).unwrap().to_vec::<f64>().unwrap(),
        [4.0, 27.0]
    );
    assert_eq!(
        single.pow(&wide).unwrap().to_vec::<f64>().unwrap(),
        [4.0, 27.0]
    );
    assert_eq!(
        wide.pow(&single).unwrap().to_vec::<f64>().unwrap(),
        [4.0, 27.0]
    );
    assert_eq!(
        integer.pow(&integer).unwrap().to_vec::<i32>().unwrap(),
        [4, 27]
    );
    assert_eq!(
        wide.pow_scalar(2.0).unwrap().to_vec::<f64>().unwrap(),
        [4.0, 9.0]
    );
    assert_eq!(
        integer.pow_scalar(2.0).unwrap().to_vec::<f32>().unwrap(),
        [4.0, 9.0]
    );
    assert_eq!(
        integer.pow_scalar(2).unwrap().to_vec::<i32>().unwrap(),
        [4, 9]
    );
    assert_eq!(
        single
            .cast(&F64_DTYPE)
            .unwrap()
            .pow_scalar(2.0)
            .unwrap()
            .to_vec::<f64>()
            .unwrap(),
        [4.0, 9.0]
    );

    for source in [&wide, &integer] {
        let mut target = Tensor::from_slice(&[2.0_f32, 3.0]).unwrap();
        target.pow_(source).unwrap();
        assert_eq!(target.to_vec::<f32>().unwrap(), [4.0, 27.0]);
    }

    let mut target = integer.clone();
    assert_eq!(target.pow_(&single).unwrap_err().kind(), ErrorKind::Dtype);
    assert_eq!(target.to_vec::<i32>().unwrap(), [2, 3]);

    let boolean = Tensor::from_bool_slice(&[true, false]).unwrap();
    assert_eq!(
        boolean.pow(&boolean).expect_err("Bool pair").kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn new_float_dtypes_preserve_snapshot_power() {
    for mut base in [
        Tensor::from_slice(&[2.0f64, 3.0]).unwrap(),
        Tensor::from_slice(&[
            train_station::F16::from_f32(2.0),
            train_station::F16::from_f32(3.0),
        ])
        .unwrap(),
        Tensor::from_slice(&[
            train_station::Bf16::from_f32(2.0),
            train_station::Bf16::from_f32(3.0),
        ])
        .unwrap(),
    ] {
        let original = base.clone();
        let exponent = Tensor::from_slice(&[3.0f64])
            .unwrap()
            .cast(base.dtype())
            .unwrap();

        base.pow_(&exponent).unwrap();
        assert_eq!(base.dtype().identity(), original.dtype().identity());
        assert_eq!(
            base.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [8.0, 27.0]
        );
        assert_eq!(
            original.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
            [2.0, 3.0]
        );
    }
}

/// The forced scalar forward tier, at one and four workers, produces the LibTorch grid and the
/// bits of the default selection (the vector tiers are pinned to the scalar bits in the library).
#[test]
fn forced_scalar_tier_matches_the_default_selection() {
    let (bases, exponents) = grid();
    let count = bases.len();

    let default_bits: Vec<u32> = tensor(&bases, &[count])
        .pow(&tensor(&exponents, &[count]))
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();

    for workers in [1, 4] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .dispatch_trace_limit(8)
            .dispatch_mode(DispatchMode::force("pow_cpu_scalar", "1.0.0"))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let output = tensor(&bases, &[count])
                .pow(&tensor(&exponents, &[count]))
                .unwrap();

            let bits: Vec<u32> = output
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect();

            for (index, (&got, &want)) in bits.iter().zip(&default_bits).enumerate() {
                assert!(
                    got == want || (f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan()),
                    "workers {workers} cell {index}: {got:#010x} vs {want:#010x}"
                );
            }

            check_tensor_grid();
        });

        assert_eq!(runtime.selected_paths()[0].name, "pow_cpu_scalar");
    }
}
