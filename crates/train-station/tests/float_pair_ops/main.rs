//! `atan2`, `atan2_`, `logaddexp`, `maximum` and `minimum` against LibTorch 2.14 at the
//! public contract. The tables are the F32 bit patterns of the native probe
//! over a 16 x 16 special-value grid (the infinities, NaN, both zeros, a subnormal, values whose
//! square or exponential overflows) at a finite, a signed-zero, an infinite and a NaN seed. Each
//! gradient is checked at the demand of both slots, only the left slot and only the right slot.
//! Also here: a result of rank nine, the empty shapes, the refused broadcast and dtype, and the
//! in-place `atan2_` rules (an expansion is refused, a failed update leaves the handle whole, a
//! tracked leaf is refused). A finite value or gradient must agree within a few ULP; zeros,
//! infinities and NaN classes agree exactly, including the sign of a zero.
#![allow(clippy::min_ident_chars)]
mod broadcast;
mod in_place;
mod tables;

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor, TensorError};

use tables::{
    ATAN2_LEFT_GRAD_0, ATAN2_LEFT_GRAD_1, ATAN2_LEFT_GRAD_2, ATAN2_LEFT_GRAD_3,
    ATAN2_RANK_NINE_LEFT_GRAD, ATAN2_RANK_NINE_RIGHT_GRAD, ATAN2_RANK_NINE_VALUE,
    ATAN2_RIGHT_GRAD_0, ATAN2_RIGHT_GRAD_1, ATAN2_RIGHT_GRAD_2, ATAN2_RIGHT_GRAD_3, ATAN2_VALUE,
    LOGADDEXP_LEFT_GRAD_0, LOGADDEXP_LEFT_GRAD_1, LOGADDEXP_LEFT_GRAD_2, LOGADDEXP_LEFT_GRAD_3,
    LOGADDEXP_RANK_NINE_LEFT_GRAD, LOGADDEXP_RANK_NINE_RIGHT_GRAD, LOGADDEXP_RANK_NINE_VALUE,
    LOGADDEXP_RIGHT_GRAD_0, LOGADDEXP_RIGHT_GRAD_1, LOGADDEXP_RIGHT_GRAD_2, LOGADDEXP_RIGHT_GRAD_3,
    LOGADDEXP_VALUE, MAXIMUM_LEFT_GRAD_0, MAXIMUM_LEFT_GRAD_1, MAXIMUM_LEFT_GRAD_2,
    MAXIMUM_LEFT_GRAD_3, MAXIMUM_RANK_NINE_LEFT_GRAD, MAXIMUM_RANK_NINE_RIGHT_GRAD,
    MAXIMUM_RANK_NINE_VALUE, MAXIMUM_RIGHT_GRAD_0, MAXIMUM_RIGHT_GRAD_1, MAXIMUM_RIGHT_GRAD_2,
    MAXIMUM_RIGHT_GRAD_3, MAXIMUM_VALUE, MINIMUM_LEFT_GRAD_0, MINIMUM_LEFT_GRAD_1,
    MINIMUM_LEFT_GRAD_2, MINIMUM_LEFT_GRAD_3, MINIMUM_RANK_NINE_LEFT_GRAD,
    MINIMUM_RANK_NINE_RIGHT_GRAD, MINIMUM_RANK_NINE_VALUE, MINIMUM_RIGHT_GRAD_0,
    MINIMUM_RIGHT_GRAD_1, MINIMUM_RIGHT_GRAD_2, MINIMUM_RIGHT_GRAD_3, MINIMUM_VALUE, SEEDS, VALUES,
};

const LEFT_SHAPE: [usize; 9] = [2, 1, 3, 1, 2, 1, 1, 1, 1];
const RIGHT_SHAPE: [usize; 9] = [1, 2, 1, 1, 2, 1, 1, 1, 3];
const RESULT_SHAPE: [usize; 9] = [2, 2, 3, 1, 2, 1, 1, 1, 3];

/// One operation under test with its LibTorch tables.
struct Case {
    name: &'static str,
    apply: fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
    /// The ULP distance a finite value or gradient may differ from LibTorch's.
    ulps: u32,
    value: &'static [u32],
    left_grads: [&'static [u32]; 4],
    right_grads: [&'static [u32]; 4],
    rank_nine: [&'static [u32]; 3],
    /// The correctly rounded gradient of a cell where LibTorch's rounded f32 arithmetic loses it
    /// (an overflowed or flushed reciprocal, an overflowed exponential): this library keeps the
    /// accurate value there, so the table word is replaced. `None` keeps LibTorch's word.
    accurate: fn(&Cell) -> Option<f32>,
    /// A tie between `-0` and `+0` returns the left operand's bits. LibTorch's winner there depends
    /// on the lane (the left bits in a scalar tail, the right bits in the vector body of the
    /// host's width, see the probe's `ZEROTIE` rows), so the table word is not a contract.
    zero_tie_left: bool,
}

/// One cell of the grid: both operands, the seed and the slot whose partial is read.
#[derive(Clone, Copy)]
struct Cell {
    seed: f32,
    left: f32,
    right: f32,
    left_slot: bool,
}

/// No cell of `maximum` or `minimum` differs from LibTorch's gradient.
fn exact(_cell: &Cell) -> Option<f32> {
    None
}

/// `atan2` partial at finite operands whose f32 `x * x + y * y` is not a normal number
/// (overflow, flush or a subnormal sum): LibTorch's masked reciprocal gives a zero (or an infinity
/// from a subnormal sum), the partial is `seed * num / (x^2 + y^2)` in double precision. The
/// origin and every infinite or NaN operand follow LibTorch's arithmetic and are not here.
fn atan2_accurate(cell: &Cell) -> Option<f32> {
    let Cell {
        seed,
        left: y,
        right: x,
        left_slot,
    } = *cell;

    if !(y.is_finite() && x.is_finite()) || (y == 0.0 && x == 0.0) || (x * x + y * y).is_normal() {
        return None;
    }

    let numerator = if left_slot {
        f64::from(x)
    } else {
        -f64::from(y)
    };
    let denominator = f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y);

    Some((f64::from(seed) * numerator / denominator) as f32)
}

/// `logaddexp` partial at finite operands whose f32 gap makes LibTorch's `exp(other - self)`
/// overflow (a gap above 88.72): the weight `sigma(own - other)` is a subnormal or zero and the
/// partial is `seed * weight` in double precision (LibTorch: `seed / inf`, NaN for an infinite seed).
fn logaddexp_accurate(cell: &Cell) -> Option<f32> {
    let Cell {
        seed,
        left,
        right,
        left_slot,
    } = *cell;

    let (own, other) = if left_slot {
        (left, right)
    } else {
        (right, left)
    };

    if !(left.is_finite() && right.is_finite()) || other - own <= 88.722_84 {
        return None;
    }

    let gap = f64::from(own) - f64::from(other);
    let weight = if gap >= 0.0 {
        1.0 / (1.0 + (-gap).exp())
    } else {
        gap.exp() / (1.0 + gap.exp())
    };

    Some((f64::from(seed) * weight) as f32)
}

fn cases() -> [Case; 4] {
    [
        Case {
            name: "atan2",
            apply: Tensor::atan2,
            ulps: 4,
            value: ATAN2_VALUE,
            left_grads: [
                ATAN2_LEFT_GRAD_0,
                ATAN2_LEFT_GRAD_1,
                ATAN2_LEFT_GRAD_2,
                ATAN2_LEFT_GRAD_3,
            ],
            right_grads: [
                ATAN2_RIGHT_GRAD_0,
                ATAN2_RIGHT_GRAD_1,
                ATAN2_RIGHT_GRAD_2,
                ATAN2_RIGHT_GRAD_3,
            ],
            rank_nine: [
                ATAN2_RANK_NINE_VALUE,
                ATAN2_RANK_NINE_LEFT_GRAD,
                ATAN2_RANK_NINE_RIGHT_GRAD,
            ],
            accurate: atan2_accurate,
            zero_tie_left: false,
        },
        Case {
            name: "logaddexp",
            apply: Tensor::logaddexp,
            ulps: 4,
            value: LOGADDEXP_VALUE,
            left_grads: [
                LOGADDEXP_LEFT_GRAD_0,
                LOGADDEXP_LEFT_GRAD_1,
                LOGADDEXP_LEFT_GRAD_2,
                LOGADDEXP_LEFT_GRAD_3,
            ],
            right_grads: [
                LOGADDEXP_RIGHT_GRAD_0,
                LOGADDEXP_RIGHT_GRAD_1,
                LOGADDEXP_RIGHT_GRAD_2,
                LOGADDEXP_RIGHT_GRAD_3,
            ],
            rank_nine: [
                LOGADDEXP_RANK_NINE_VALUE,
                LOGADDEXP_RANK_NINE_LEFT_GRAD,
                LOGADDEXP_RANK_NINE_RIGHT_GRAD,
            ],
            accurate: logaddexp_accurate,
            zero_tie_left: false,
        },
        Case {
            name: "maximum",
            apply: Tensor::maximum,
            ulps: 0,
            value: MAXIMUM_VALUE,
            left_grads: [
                MAXIMUM_LEFT_GRAD_0,
                MAXIMUM_LEFT_GRAD_1,
                MAXIMUM_LEFT_GRAD_2,
                MAXIMUM_LEFT_GRAD_3,
            ],
            right_grads: [
                MAXIMUM_RIGHT_GRAD_0,
                MAXIMUM_RIGHT_GRAD_1,
                MAXIMUM_RIGHT_GRAD_2,
                MAXIMUM_RIGHT_GRAD_3,
            ],
            rank_nine: [
                MAXIMUM_RANK_NINE_VALUE,
                MAXIMUM_RANK_NINE_LEFT_GRAD,
                MAXIMUM_RANK_NINE_RIGHT_GRAD,
            ],
            accurate: exact,
            zero_tie_left: true,
        },
        Case {
            name: "minimum",
            apply: Tensor::minimum,
            ulps: 0,
            value: MINIMUM_VALUE,
            left_grads: [
                MINIMUM_LEFT_GRAD_0,
                MINIMUM_LEFT_GRAD_1,
                MINIMUM_LEFT_GRAD_2,
                MINIMUM_LEFT_GRAD_3,
            ],
            right_grads: [
                MINIMUM_RIGHT_GRAD_0,
                MINIMUM_RIGHT_GRAD_1,
                MINIMUM_RIGHT_GRAD_2,
                MINIMUM_RIGHT_GRAD_3,
            ],
            rank_nine: [
                MINIMUM_RANK_NINE_VALUE,
                MINIMUM_RANK_NINE_LEFT_GRAD,
                MINIMUM_RANK_NINE_RIGHT_GRAD,
            ],
            accurate: exact,
            zero_tie_left: true,
        },
    ]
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
        && actual.to_bits().abs_diff(wanted.to_bits()) <= limit
}

/// A label for a comparison and the ULP distance a finite value may differ by.
struct Check<'a> {
    label: &'a str,
    ulps: u32,
}

impl Check<'_> {
    fn agrees(&self, actual: &[f32], wanted: &[u32]) {
        let (label, limit) = (self.label, self.ulps);
        assert_eq!(actual.len(), wanted.len(), "{label}: length");

        let wrong: Vec<String> = actual
            .iter()
            .zip(wanted)
            .enumerate()
            .filter(|&(_, (&got, &word))| !agrees(got, word, limit))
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

/// The flattened left-major grid of every operand against every operand.
fn grid() -> (Vec<f32>, Vec<f32>) {
    let mut left = Vec::new();
    let mut right = Vec::new();

    for &a in VALUES {
        for &b in VALUES {
            left.push(f32::from_bits(a));
            right.push(f32::from_bits(b));
        }
    }

    (left, right)
}

/// Check the grid value and every seeded gradient at every demand against LibTorch.
fn check_grid(case: &Case) {
    let (left, right) = grid();
    let count = left.len();
    let name = case.name;

    for (index, &seed_word) in SEEDS.iter().enumerate() {
        let seed = vec![f32::from_bits(seed_word); count];
        let label = format!("{name} seed {:?}", f32::from_bits(seed_word));
        let seed_value = f32::from_bits(seed_word);

        let wanted = |table: &[u32], left_slot: bool| -> Vec<u32> {
            let mut words = table.to_vec();

            for (word, (&a, &b)) in words.iter_mut().zip(left.iter().zip(&right)) {
                if let Some(value) = (case.accurate)(&Cell {
                    seed: seed_value,
                    left: a,
                    right: b,
                    left_slot,
                }) {
                    *word = value.to_bits();
                }
            }

            words
        };

        let wanted_left = wanted(case.left_grads[index], true);
        let wanted_right = wanted(case.right_grads[index], false);

        // Both slots requested.
        let a = tracked(&left, &[count]);
        let b = tracked(&right, &[count]);
        let output = (case.apply)(&a, &b).unwrap();

        let mut value = case.value.to_vec();
        for (word, (&x, &y)) in value.iter_mut().zip(left.iter().zip(&right)) {
            if case.zero_tie_left && x == 0.0 && y == 0.0 {
                *word = x.to_bits();
            }
        }

        Check {
            label: &format!("{label} value"),
            ulps: case.ulps,
        }
        .agrees(&output.to_vec::<f32>().unwrap(), &value);

        backward(&output, &seed);
        Check {
            label: &format!("{label} left"),
            ulps: case.ulps,
        }
        .agrees(&grad(&a), &wanted_left);
        Check {
            label: &format!("{label} right"),
            ulps: case.ulps,
        }
        .agrees(&grad(&b), &wanted_right);

        // Only the left slot requested: the right slot is never produced.
        let a = tracked(&left, &[count]);
        let constant = tensor(&right, &[count]);
        backward(&(case.apply)(&a, &constant).unwrap(), &seed);
        Check {
            label: &format!("{label} left only"),
            ulps: case.ulps,
        }
        .agrees(&grad(&a), &wanted_left);
        assert!(
            constant.grad().is_none(),
            "{label}: constant right has a gradient"
        );

        // Only the right slot requested.
        let constant = tensor(&left, &[count]);
        let b = tracked(&right, &[count]);
        backward(&(case.apply)(&constant, &b).unwrap(), &seed);
        Check {
            label: &format!("{label} right only"),
            ulps: case.ulps,
        }
        .agrees(&grad(&b), &wanted_right);
        assert!(
            constant.grad().is_none(),
            "{label}: constant left has a gradient"
        );
    }
}

/// The 256 pairs of values and every seeded gradient (a finite, a signed-zero, an infinite and a
/// NaN seed) at the demand of both slots, only the left and only the right, for each operation.
#[test]
fn grids_match_libtorch_at_every_seed_and_demand() {
    for case in cases() {
        check_grid(&case);
    }
}

/// The forced scalar forward tier of `atan2` and `logaddexp`, at one and four workers, produces the
/// LibTorch grid (the vector tiers are pinned to the scalar bits in the library).
#[test]
fn forced_scalar_tier_matches_libtorch() {
    for (name, version) in [("atan2", "1.0.0"), ("logaddexp", "1.0.0")] {
        for workers in [1, 4] {
            let runtime = Runtime::builder()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_trace_limit(8)
                .dispatch_mode(DispatchMode::force(format!("{name}_cpu_scalar"), version))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                for case in cases().iter().filter(|case| case.name == name) {
                    check_grid(case);
                }
            });

            assert_eq!(
                runtime.selected_paths()[0].name,
                format!("{name}_cpu_scalar")
            );
        }
    }
}
