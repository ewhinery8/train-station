//! The b underscore methods on an I32 target: a snapshot update with no gradient state.
//! Integer targets never track, so the checks are exact bytes, result dtype and the
//! refusal state; a quotient whose result would be float is a `Dtype` refusal.
use crate::common::*;

type Apply = fn(&mut Tensor, &Tensor) -> Result<(), TensorError>;
type Reference = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

struct Case {
    name: &'static str,
    /// `None` when the integer update succeeds, else the refusal it must give.
    refused: Option<ErrorKind>,
    apply: Apply,
    reference: Reference,
}

macro_rules! binary {
    ($name:literal, $refused:expr, $inplace:ident, $outofplace:ident) => {
        Case {
            name: $name,
            refused: $refused,
            apply: |target, other| target.$inplace(other),
            reference: |source, other| source.$outofplace(other),
        }
    };
}

const TARGET: [i32; 3] = [12, -7, 5];
const OPERAND: [i32; 3] = [3, 2, 1];

fn cases() -> Vec<Case> {
    vec![
        binary!("add_", None, add_, add),
        binary!("sub_", None, sub_, sub),
        binary!("mul_", None, mul_, mul),
        binary!("div_", Some(ErrorKind::Dtype), div_, div),
        binary!("div_trunc_", None, div_trunc_, div_trunc),
        binary!("div_floor_", None, div_floor_, div_floor),
        binary!("remainder_", None, remainder_, remainder),
        binary!("fmod_", None, fmod_, fmod),
        binary!("pow_", None, pow_, pow),
        binary!("atan2_", Some(ErrorKind::Dtype), atan2_, atan2),
        binary!("bitwise_and_", None, bitwise_and_, bitwise_and),
        binary!("bitwise_or_", None, bitwise_or_, bitwise_or),
        binary!("bitwise_xor_", None, bitwise_xor_, bitwise_xor),
        binary!("shift_left_", None, shift_left_, shift_left),
        binary!("shift_right_", None, shift_right_, shift_right),
    ]
}

fn raw(tensor: &Tensor) -> Vec<i32> {
    tensor.to_vec::<i32>().unwrap()
}

fn oversized() -> Tensor {
    Tensor::from_iter(1..=6, &[2, 3]).unwrap()
}

#[test]
fn integer_updates_are_snapshots_with_an_exact_result_or_an_unchanged_refusal() {
    for case in cases() {
        let mut target = ints(&TARGET);
        let alias = target.clone();
        let other = ints(&OPERAND);
        let outcome = (case.apply)(&mut target, &other);

        match case.refused {
            None => {
                outcome.unwrap();
                let want = (case.reference)(&ints(&TARGET), &other).unwrap();
                assert_eq!(raw(&target), raw(&want), "{}", case.name);
                assert_eq!(
                    target.dtype().identity(),
                    I32_DTYPE.identity(),
                    "{}",
                    case.name
                );
            }
            Some(expected) => {
                assert_eq!(kind(outcome), expected, "{}", case.name);
                assert_eq!(raw(&target), TARGET, "{} unchanged", case.name);
            }
        }

        assert_eq!(raw(&alias), TARGET, "{} alias", case.name);
        assert_eq!(target.shape(), [3], "{}", case.name);
    }
}

#[test]
fn integer_updates_refuse_expansion_and_tracking_and_keep_the_target() {
    for case in cases() {
        let mut target = ints(&TARGET);
        let outcome = (case.apply)(&mut target, &oversized());

        // `div_` and promoted `atan2_` check expansion before refusing the float result dtype.
        // `pow_` is a legal integer update, so an oversized operand fails the shape check.
        let expected = match case.name {
            "div_" | "atan2_" => ErrorKind::Shape,
            _ => case.refused.unwrap_or(ErrorKind::Shape),
        };

        assert_eq!(kind(outcome), expected, "{} expansion", case.name);
        assert_eq!(raw(&target), TARGET, "{}", case.name);
        assert_eq!(
            target.dtype().identity(),
            I32_DTYPE.identity(),
            "{}",
            case.name
        );
        assert_eq!(target.shape(), [3], "{}", case.name);

        // No gradient slot exists for an integer: the update needs no grad-mode check and
        // the target cannot become a leaf.
        assert_eq!(
            kind(ints(&TARGET).requires_grad(true)),
            ErrorKind::Dtype,
            "{}",
            case.name
        );
    }
}

#[test]
fn bitwise_not_flips_every_bit_in_place_and_keeps_an_alias() {
    let mut target = ints(&TARGET);
    let alias = target.clone();
    target.bitwise_not_().unwrap();
    assert_eq!(raw(&target), [!12, !-7, !5]);
    assert_eq!(raw(&target), raw(&ints(&TARGET).bitwise_not().unwrap()));
    assert_eq!(raw(&alias), TARGET);

    // A float target has no bit pattern to flip: refused and unchanged.
    let mut float = plain(&[1.0, 2.0]);
    assert_eq!(kind(float.bitwise_not_()), ErrorKind::Dtype);
    assert_eq!(bits(&float), bits(&plain(&[1.0, 2.0])));
}

#[test]
fn every_integer_form_is_present() {
    // Thirteen census binary forms (`div_` and `atan2_` refuse integers; `pow_` succeeds) and
    // the two forms outside the census, `div_floor_` and `fmod_`; `bitwise_not_` has its own test.
    assert_eq!(cases().len(), 15);
}
