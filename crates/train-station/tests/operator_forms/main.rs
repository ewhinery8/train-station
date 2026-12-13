//! Every `std::ops` form on `Tensor` reaches its method. The 30 arithmetic
//! forms (`Add`, `Sub`, `Mul`, `Div`, `Rem`: four binary and two assignment forms each), the
//! 30 integer-operator forms (`BitAnd`, `BitOr`, `BitXor`, `Shl`, `Shr`), the four `Neg` and
//! `Not` forms and the 42 scalar forms (`tensor ⊕ scalar` by reference and by value for the five
//! arithmetic traits, and `scalar + tensor` and `scalar * tensor` both ways, each for `f64`, `i64`
//! and `bool`) give the method's values and dtype on every dtype, or panic with the method's error
//! kind and message, and a failed assignment leaves its target unchanged.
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

/// One arithmetic trait with a scalar operand: the out-of-place method and the operator forms that
/// call it, with the tensor on the left and, for `Add` and `Mul`, with the scalar on the left.
struct ScalarForms<S> {
    name: &'static str,
    method: fn(&Tensor, S) -> Result<Tensor, TensorError>,
    tensor_left: [fn(&Tensor, S) -> Tensor; 2],
    scalar_left: Vec<fn(&Tensor, S) -> Tensor>,
}

macro_rules! scalar_forms {
    ($scalar:ty) => {
        [
            ScalarForms::<$scalar> {
                name: "Add",
                method: Tensor::add_scalar,
                tensor_left: [|a, s| a + s, |a, s| a.clone() + s],
                scalar_left: vec![|a, s| s + a, |a, s| s + a.clone()],
            },
            ScalarForms::<$scalar> {
                name: "Sub",
                method: Tensor::sub_scalar,
                tensor_left: [|a, s| a - s, |a, s| a.clone() - s],
                scalar_left: Vec::new(),
            },
            ScalarForms::<$scalar> {
                name: "Mul",
                method: Tensor::mul_scalar,
                tensor_left: [|a, s| a * s, |a, s| a.clone() * s],
                scalar_left: vec![|a, s| s * a, |a, s| s * a.clone()],
            },
            ScalarForms::<$scalar> {
                name: "Div",
                method: Tensor::div_scalar,
                tensor_left: [|a, s| a / s, |a, s| a.clone() / s],
                scalar_left: Vec::new(),
            },
            ScalarForms::<$scalar> {
                name: "Rem",
                method: Tensor::remainder_scalar,
                tensor_left: [|a, s| a % s, |a, s| a.clone() % s],
                scalar_left: Vec::new(),
            },
        ]
    };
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
                                Some(format!("{:?}: {}", error.kind(), error.message())),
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
                                Some(format!("{:?}: {}", error.kind(), error.message())),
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
                        Some(format!("{:?}: {}", error.kind(), error.message())),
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
                        Some(format!("{:?}: {}", error.kind(), error.message())),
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
                            Some(format!("{:?}: {}", error.kind(), error.message())),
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
    // Integer negation wraps; a Bool is refused by the method itself, so the
    // operator panics with it.
    assert!(panic_message(|| drop(-&bools)).is_some());
    assert_eq!((-&ints).to_vec::<i32>().unwrap(), [0, -5]);
    assert_eq!((-bytes).to_vec::<u8>().unwrap(), [0, 1]);
}

/// Runs every form in `families` with `scalar` and compares it with the method. Returns the
/// accepted and refused counts.
fn check_scalar_forms<S: Copy + std::fmt::Debug>(
    left: &Tensor,
    scalar: S,
    families: &[ScalarForms<S>],
) -> (usize, usize) {
    let (mut accepted, mut refused) = (0, 0);

    for family in families {
        let label = format!("{} {:?} {scalar:?}", family.name, left.dtype().identity());
        let method = (family.method)(left, scalar);
        for form in family.tensor_left.iter().chain(&family.scalar_left) {
            let mut got = None;
            let message = panic_message(|| got = Some(form(left, scalar)));
            match &method {
                Ok(expected) => {
                    assert!(message.is_none(), "{label}: panicked");
                    assert_eq!(signature(&got.unwrap()), signature(expected), "{label}");
                    accepted += 1;
                }
                Err(error) => {
                    assert_eq!(
                        message,
                        Some(format!("{:?}: {}", error.kind(), error.message())),
                        "{label}"
                    );
                    refused += 1;
                }
            }
        }
    }

    (accepted, refused)
}

#[test]
fn scalar_forms_reach_their_methods_on_every_dtype() {
    let (mut accepted, mut refused) = (0usize, 0usize);
    let mut count = |(more_accepted, more_refused): (usize, usize)| {
        accepted += more_accepted;
        refused += more_refused;
    };

    for dtype in dtypes() {
        let left = operand(&[1.0, 2.0, 3.0, 0.0], &[2, 2], dtype);
        count(check_scalar_forms(&left, -1.5f64, &scalar_forms!(f64)));
        count(check_scalar_forms(&left, 0.1f64, &scalar_forms!(f64)));
        count(check_scalar_forms(&left, 3i64, &scalar_forms!(i64)));
        count(check_scalar_forms(&left, -2i64, &scalar_forms!(i64)));
        count(check_scalar_forms(&left, true, &scalar_forms!(bool)));
    }

    // 15 dtypes x 5 scalars x 14 forms. Sub with Bool and Rem on complex are refused.
    assert_eq!(accepted + refused, 15 * 5 * 14);
    assert!(accepted > 900 && refused > 50, "{accepted} {refused}");
}

#[test]
fn literal_scalars_infer_their_types() {
    let x = Tensor::from_slice(&[1.0f64, -3.0]).unwrap();
    let signature_of = |result: Result<Tensor, TensorError>| signature(&result.unwrap());

    // One impl per literal kind: an unsuffixed float is f64 and an unsuffixed integer is i64, so
    // the result's type is known in a method call. 0.1 differs from 0.1f32 widened.
    assert_eq!(signature(&(&x * 0.1)), signature_of(x.mul_scalar(0.1f64)));
    assert_ne!(signature(&(&x * 0.1)), signature_of(x.mul_scalar(0.1f32)));
    assert_eq!((&x * 0.5).to_vec::<f64>().unwrap(), [0.5, -1.5]);
    assert_eq!((0.5 * &x).to_vec::<f64>().unwrap(), [0.5, -1.5]);
    assert_eq!((0.5 + &x).to_vec::<f64>().unwrap(), [1.5, -2.5]);
    assert_eq!((&x / 0.5).to_vec::<f64>().unwrap(), [2.0, -6.0]);
    let sum = (&x + 2).sum().unwrap();
    assert_eq!(sum.to_vec::<f64>().unwrap(), [2.0]);
    let scaled = &x * 0.5;
    assert_eq!(scaled.dtype().identity(), x.dtype().identity());

    // Integer literals keep an integer dtype.
    let counts = Tensor::from_slice(&[4i16, -7]).unwrap();
    assert_eq!((&counts + 1).to_vec::<i16>().unwrap(), [5, -6]);
    assert_eq!((2 * &counts).to_vec::<i16>().unwrap(), [8, -14]);
    assert_eq!((&counts % 3).to_vec::<i16>().unwrap(), [1, 2]);

    // f32 and i32 values widen exactly; by-value receivers and a nested optimizer-style step.
    let (single, int) = (2.0f32, 1i32);
    assert_eq!(
        (x.clone() * f64::from(single)).to_vec::<f64>().unwrap(),
        [2.0, -6.0]
    );
    assert_eq!(
        (counts.clone() - i64::from(int)).to_vec::<i16>().unwrap(),
        [3, -8]
    );
    let (parameter, gradient, learning_rate) = (x.clone(), x.clone(), 0.5);
    let stepped = &parameter - &(&gradient * learning_rate);
    assert_eq!(stepped.to_vec::<f64>().unwrap(), [0.5, -1.5]);

    // `x - true` compiles and panics with the method's refusal of a Bool operand.
    let error = x.sub_scalar(true).unwrap_err();
    let message = panic_message(|| drop(x.clone() - true));
    assert_eq!(
        message,
        Some(format!("{:?}: {}", error.kind(), error.message()))
    );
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
    assert_eq!(
        message,
        Some(format!("{:?}: {}", error.kind(), error.message()))
    );
    let message = panic_message(|| leaf *= other.clone());
    assert!(message.is_some());
    assert_eq!(leaf.to_vec::<f32>().unwrap(), [1.0, 2.0]);
}
