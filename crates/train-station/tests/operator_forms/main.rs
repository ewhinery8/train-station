//! R03.03b15 to b17: every `std::ops` form on `Tensor` reaches its method. The 30 arithmetic
//! forms (`Add`, `Sub`, `Mul`, `Div`, `Rem`: four binary and two assignment forms each), the
//! 30 integer-operator forms (`BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr`) and the four `Neg` and
//! `Not` forms give the method's values and dtype on every dtype, or panic with the method's
//! error kind and message, and a failed assignment leaves its target unchanged.
#![allow(clippy::min_ident_chars)]
use std::cell::{Cell, RefCell};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Once;

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, BackwardOptions, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions,
    Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Tensor,
    TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
};

mod panics;

const OPERATOR_FILE: &str = file!();

/// A value converted to Bool is `value != 0`, so every operand value reaches every dtype.
const TRUNCATE: CastOptions = CastOptions {
    mode: CastMode::Truncate,
};

type Binary = fn(&Tensor, &Tensor) -> Tensor;
/// A unary operator: its name, its method and its two forms (by reference and by value).
type Unary = (
    &'static str,
    fn(&Tensor) -> Result<Tensor, TensorError>,
    [fn(&Tensor) -> Tensor; 2],
);
type Assign = fn(&mut Tensor, &Tensor);

/// One operator trait pair: its four binary forms, two assignment forms and the methods they call.
struct Forms {
    name: &'static str,
    method: fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
    inplace: fn(&mut Tensor, &Tensor) -> Result<(), TensorError>,
    binary: [Binary; 4],
    assign: [Assign; 2],
}

macro_rules! forms {
    ($name:literal, $op:tt, $assign:tt, $method:ident, $inplace:ident) => {
        Forms {
            name: $name,
            method: Tensor::$method,
            inplace: Tensor::$inplace,
            binary: [
                |a, b| a $op b,
                |a, b| a.clone() $op b,
                |a, b| a $op b.clone(),
                |a, b| a.clone() $op b.clone(),
            ],
            assign: [|a, b| *a $assign b, |a, b| *a $assign b.clone()],
        }
    };
}

fn all_forms() -> [Forms; 10] {
    [
        forms!("Add", +, +=, add, add_),
        forms!("Sub", -, -=, sub, sub_),
        forms!("Mul", *, *=, mul, mul_),
        forms!("Div", /, /=, div, div_),
        forms!("Rem", %, %=, remainder, remainder_),
        forms!("BitAnd", &, &=, bitwise_and, bitwise_and_),
        forms!("BitOr", |, |=, bitwise_or, bitwise_or_),
        forms!("BitXor", ^, ^=, bitwise_xor, bitwise_xor_),
        forms!("Shl", <<, <<=, shift_left, shift_left_),
        forms!("Shr", >>, >>=, shift_right, shift_right_),
    ]
}

fn unary_forms() -> [Unary; 2] {
    [
        ("Neg", Tensor::neg, [|a| -a, |a| -a.clone()]),
        ("Not", Tensor::bitwise_not, [|a| !a, |a| !a.clone()]),
    ]
}

fn dtypes() -> [&'static Dtype; 15] {
    [
        &BOOL_DTYPE,
        &U8_DTYPE,
        &I8_DTYPE,
        &I16_DTYPE,
        &I32_DTYPE,
        &I64_DTYPE,
        &U16_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &F32_DTYPE,
        &F64_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ]
}

/// `values` as an F32 tensor of `shape` cast to `dtype`.
fn operand(values: &[f32], shape: &[usize], dtype: &Dtype) -> Tensor {
    let source = Tensor::from_slice(values).unwrap().reshape(shape).unwrap();
    source.cast_with(dtype, TRUNCATE).unwrap()
}

/// The dtype name, shape and every element as exact bit pairs (complex, so every dtype is one form).
fn signature(tensor: &Tensor) -> (String, Vec<usize>, Vec<(u64, u64)>) {
    let wide = tensor.cast(&C128_DTYPE).unwrap();
    let bits = |pair: &C128| (pair.re.to_bits(), pair.im.to_bits());
    let values = wide.to_vec::<C128>().unwrap().iter().map(bits).collect();

    (
        format!("{:?}", tensor.dtype().identity()),
        tensor.shape().to_vec(),
        values,
    )
}

thread_local! {
    /// Set while `panic_message` runs a call that is expected to panic on this thread.
    static EXPECTED: Cell<bool> = const { Cell::new(false) };
    static PANIC_LOCATION: RefCell<Option<(String, u32)>> = const { RefCell::new(None) };
}

/// The panic message of `call`, or `None` when it returned. Expected panics print nothing.
fn panic_message(call: impl FnOnce()) -> Option<String> {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if EXPECTED.with(Cell::get) {
                PANIC_LOCATION.with(|location| {
                    *location.borrow_mut() = info
                        .location()
                        .map(|location| (location.file().to_owned(), location.line()));
                });
            } else {
                default(info);
            }
        }));
    });

    PANIC_LOCATION.with(|location| *location.borrow_mut() = None);
    EXPECTED.with(|flag| flag.set(true));
    let outcome = catch_unwind(AssertUnwindSafe(call));
    EXPECTED.with(|flag| flag.set(false));

    outcome.err().map(|payload| {
        payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| {
                payload
                    .downcast_ref::<&str>()
                    .map(|text| (*text).to_owned())
            })
            .expect("the panic carries the error text")
    })
}

#[test]
fn binary_forms_reach_their_methods_on_every_dtype() {
    let mut accepted = 0usize;
    let mut refused = 0usize;

    for dtype in dtypes() {
        // A [2, 2] left beside a broadcast [2] right and beside an equal-shape right.
        let left = operand(&[1.0, 2.0, 3.0, 1.0], &[2, 2], dtype);
        let rights = [
            operand(&[2.0, 1.0], &[2], dtype),
            operand(&[1.0, 2.0, 1.0, 3.0], &[2, 2], dtype),
        ];
        for forms in all_forms() {
            for right in &rights {
                let label = format!("{} {:?}", forms.name, dtype.identity());
                let method = (forms.method)(&left, right);
                for form in forms.binary {
                    let mut got = None;
                    let message = panic_message(|| got = Some(form(&left, right)));
                    match &method {
                        Ok(expected) => {
                            assert!(message.is_none(), "{label}: panicked");
                            assert_eq!(signature(&got.unwrap()), signature(expected), "{label}");
                            accepted += 1;
                        }
                        Err(error) => {
                            assert_eq!(
                                message,
                                Some(format!("{:?}: {error}", error.kind())),
                                "{label}"
                            );
                            refused += 1;
                        }
                    }
                }

                let mut staged = left.clone();
                let inplace = (forms.inplace)(&mut staged, right);
                for form in forms.assign {
                    let mut target = left.clone();
                    let message = panic_message(|| form(&mut target, right));
                    match &inplace {
                        Ok(()) => {
                            assert!(message.is_none(), "{label}: assign panicked");
                            assert_eq!(signature(&target), signature(&staged), "{label}");
                            accepted += 1;
                        }
                        Err(error) => {
                            assert_eq!(
                                message,
                                Some(format!("{:?}: {error}", error.kind())),
                                "{label}"
                            );
                            // A failed update leaves the target as it was.
                            assert_eq!(signature(&target), signature(&left), "{label} state");
                            refused += 1;
                        }
                    }
                }
            }
        }
    }
    // Both outcomes are exercised: a vacuous pass would need one of these to be zero.
    assert!(accepted > 1000 && refused > 300, "{accepted} {refused}");
}

#[test]
fn mixed_dtype_and_shape_failures_panic_with_the_method_message() {
    for forms in all_forms() {
        // Unbroadcastable shapes and a float operand in an integer update.
        let pair = [
            (
                operand(&[1.0, 2.0], &[2], &I32_DTYPE),
                operand(&[1.0, 2.0, 3.0], &[3], &I32_DTYPE),
            ),
            (
                operand(&[1.0, 2.0], &[2], &I32_DTYPE),
                operand(&[1.0, 2.0], &[2], &F32_DTYPE),
            ),
            (
                operand(&[1.0, 2.0], &[2], &U16_DTYPE),
                operand(&[1.0, 2.0], &[2], &I8_DTYPE),
            ),
            (
                operand(&[1.0, 2.0], &[2], &F32_DTYPE),
                operand(&[1.0, 2.0], &[2], &C64_DTYPE),
            ),
        ];
        for (left, right) in pair {
            let method = (forms.method)(&left, &right).map(|_| ());
            for form in forms.binary {
                let message = panic_message(|| drop(form(&left, &right)));
                assert_eq!(message.is_some(), method.is_err(), "{}", forms.name);
                if let Err(error) = &method {
                    assert_eq!(
                        message,
                        Some(format!("{:?}: {error}", error.kind())),
                        "{}",
                        forms.name
                    );
                }
            }

            let mut staged = left.clone();
            let inplace = (forms.inplace)(&mut staged, &right);
            for form in forms.assign {
                let mut target = left.clone();
                let message = panic_message(|| form(&mut target, &right));
                assert_eq!(message.is_some(), inplace.is_err(), "{}", forms.name);
                if let Err(error) = &inplace {
                    assert_eq!(
                        message,
                        Some(format!("{:?}: {error}", error.kind())),
                        "{}",
                        forms.name
                    );
                    assert_eq!(signature(&target), signature(&left), "{} state", forms.name);
                }
            }
        }
    }
}

#[test]
fn negation_and_not_forms_reach_their_methods() {
    let unary = unary_forms();
    let (mut accepted, mut refused) = (0usize, 0usize);

    for dtype in dtypes() {
        let input = operand(&[0.0, 1.0, 5.0, 0.0], &[2, 2], dtype);
        for (name, method, forms) in &unary {
            let expected = method(&input);
            for form in forms {
                let mut got = None;
                let message = panic_message(|| got = Some(form(&input)));
                match &expected {
                    Ok(value) => {
                        assert!(message.is_none(), "{name} {:?}", dtype.identity());
                        assert_eq!(signature(&got.unwrap()), signature(value));
                        accepted += 1;
                    }
                    Err(error) => {
                        assert_eq!(
                            message,
                            Some(format!("{:?}: {error}", error.kind())),
                            "{name}"
                        );
                        refused += 1;
                    }
                }
            }
        }
    }

    assert!(accepted >= 20 && refused >= 10, "{accepted} {refused}");

    // Pinned values: `!` is logical on Bool and bitwise on integers, and refuses floats.
    let bools = operand(&[0.0, 1.0], &[2], &BOOL_DTYPE);
    let flipped = (!&bools).cast(&I8_DTYPE).unwrap().to_vec::<i8>().unwrap();
    assert_eq!(flipped, [1, 0]);
    let bytes = Tensor::from_slice(&[0u8, 255]).unwrap();
    assert_eq!((!&bytes).to_vec::<u8>().unwrap(), [255, 0]);
    let ints = Tensor::from_slice(&[0i32, 5]).unwrap();
    assert_eq!((!&ints).to_vec::<i32>().unwrap(), [-1, -6]);
    let floats = Tensor::from_slice(&[1.0f32]).unwrap();
    assert!(panic_message(|| drop(!&floats)).is_some());
    // Integer negation wraps (R03.03c01b); a Bool is refused by the method itself, so the
    // operator panics with it.
    assert!(panic_message(|| drop(-&bools)).is_some());
    assert_eq!((-&ints).to_vec::<i32>().unwrap(), [0, -5]);
    assert_eq!((-bytes).to_vec::<u8>().unwrap(), [0, 1]);
}

/// The gradient of `mean(form(leaf, other))` with respect to `leaf` and `other`.
fn gradients(build: impl Fn(&Tensor, &Tensor) -> Tensor) -> [Vec<f32>; 2] {
    let leaf = Tensor::from_slice(&[1.5f32, -2.0, 3.0, 0.5])
        .unwrap()
        .reshape(&[2, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let other = Tensor::from_slice(&[2.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let loss = build(&leaf, &other).mean().unwrap();
    loss.backward_with(BackwardOptions::default()).unwrap();

    [&leaf, &other].map(|tensor| tensor.grad().unwrap().to_vec::<f32>().unwrap())
}

#[test]
fn operator_gradients_equal_the_method_gradients() {
    type Pair = (&'static str, Binary, fn(&Tensor, &Tensor) -> Tensor);
    let pairs: [Pair; 5] = [
        ("Add", |a, b| a + b, |a, b| a.add(b).unwrap()),
        ("Sub", |a, b| a - b, |a, b| a.sub(b).unwrap()),
        ("Mul", |a, b| a * b, |a, b| a.mul(b).unwrap()),
        ("Div", |a, b| a / b, |a, b| a.div(b).unwrap()),
        ("Rem", |a, b| a % b, |a, b| a.remainder(b).unwrap()),
    ];

    for (name, operator, method) in pairs {
        let got = gradients(operator);
        let expected = gradients(method);
        assert_eq!(got, expected, "{name}");
        assert!(got[0].iter().any(|value| *value != 0.0), "{name}");
    }

    // Negation passes the seed back negated.
    let [leaf, _] = gradients(|a, b| &(-a) + b);
    assert!(leaf.iter().all(|value| *value == -0.25));
    let [leaf, _] = gradients(|a, b| &(-a.clone()) + &b.clone());
    assert!(leaf.iter().all(|value| *value == -0.25));
}

#[test]
fn assignment_on_a_gradient_leaf_panics_and_keeps_the_leaf() {
    let mut leaf = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let other = Tensor::from_slice(&[1.0f32, 1.0]).unwrap();
    let mut staged = leaf.clone();
    let error = staged.add_(&other).unwrap_err();

    let message = panic_message(|| leaf += &other);
    assert_eq!(message, Some(format!("{:?}: {error}", error.kind())));
    let message = panic_message(|| leaf *= other.clone());
    assert!(message.is_some());
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
}
