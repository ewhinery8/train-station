//! Caller locations and diagnostic contents for every tensor operator form.

use train_station::{C64_DTYPE, Tensor, TensorError};

use super::{OPERATOR_FILE, PANIC_LOCATION, all_forms, panic_message, unary_forms};

fn assert_operator_panic(call: impl FnOnce(), error: &TensorError, caller_file: &str) {
    let message = panic_message(call).expect("the operator must panic on the method's error");
    assert!(
        message.contains(&format!("{:?}", error.kind())),
        "{message}"
    );
    assert!(message.contains(error.message()), "{message}");

    PANIC_LOCATION.with(|location| {
        let location = location.borrow();
        let (file, _) = location
            .as_ref()
            .expect("the panic hook receives a location");
        assert_eq!(file, caller_file);
    });
}

#[test]
fn operators_report_the_call_site_kind_and_message() {
    let left = Tensor::from_slice(&[1i32, 2]).unwrap();
    let right = Tensor::from_slice(&[1i32, 2, 3]).unwrap();

    for forms in all_forms() {
        let error = (forms.method)(&left, &right).expect_err("invalid shape");
        for form in forms.binary {
            // These forms contain the operator expressions in the parent test file.
            assert_operator_panic(|| drop(form(&left, &right)), &error, OPERATOR_FILE);
        }

        let mut staged = left.clone();
        let error = (forms.inplace)(&mut staged, &right).unwrap_err();
        for form in forms.assign {
            let mut target = left.clone();
            assert_operator_panic(|| form(&mut target, &right), &error, OPERATOR_FILE);
            assert_eq!(target.to_vec::<i32>().unwrap(), [1, 2]);
        }
    }

    let invalid = [
        Tensor::from_bool_slice(&[true]).unwrap(),
        Tensor::from_slice(&[1.0f32]).unwrap(),
    ];
    for ((_, method, forms), input) in unary_forms().into_iter().zip(invalid) {
        let error = method(&input).expect_err("invalid dtype");
        for form in forms {
            assert_operator_panic(|| drop(form(&input)), &error, OPERATOR_FILE);
        }
    }

    let error = left.add(&right).expect_err("invalid shape");
    let caller_line = line!() + 1;
    assert_operator_panic(|| drop(&left + &right), &error, file!());

    PANIC_LOCATION.with(|location| {
        assert_eq!(location.borrow().as_ref().unwrap().1, caller_line);
    });
}

#[test]
fn scalar_assignments_report_the_call_site_kind_and_message() {
    let leaf = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    macro_rules! check_scalar {
        ($operator:tt, $method:ident, $scalar:expr) => {{
            let mut staged = leaf.clone();
            let error = staged.$method($scalar).unwrap_err();
            let mut target = leaf.clone();
            assert_operator_panic(|| target $operator $scalar, &error, file!());
            assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, 2.0]);
        }};
    }

    macro_rules! check_assignments {
        ($scalar:expr) => {
            check_scalar!(+=, add_scalar_, $scalar);
            check_scalar!(-=, sub_scalar_, $scalar);
            check_scalar!(*=, mul_scalar_, $scalar);
            check_scalar!(/=, div_scalar_, $scalar);
            check_scalar!(%=, remainder_scalar_, $scalar);
        };
    }

    check_assignments!(2.0f32);
    check_assignments!(2.0f64);
    check_assignments!(2i32);
    check_assignments!(2i64);
    check_assignments!(true);
}

#[test]
fn scalar_operators_report_the_call_site_kind_and_message() {
    let flags = Tensor::from_bool_slice(&[true, false]).unwrap();
    let complex = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .cast(&C64_DTYPE)
        .unwrap();

    // Sub refuses Bool and Rem refuses complex for every scalar type; Add, Mul and Div accept
    // every built-in dtype on the CPU.
    macro_rules! check_refusals {
        ($scalar:expr) => {{
            let error = flags.sub_scalar($scalar).unwrap_err();
            assert_operator_panic(|| drop(&flags - $scalar), &error, file!());
            assert_operator_panic(|| drop(flags.clone() - $scalar), &error, file!());

            let error = complex.remainder_scalar($scalar).unwrap_err();
            assert_operator_panic(|| drop(&complex % $scalar), &error, file!());
            assert_operator_panic(|| drop(complex.clone() % $scalar), &error, file!());
        }};
    }

    check_refusals!(2.0);
    check_refusals!(2);
    check_refusals!(true);

    let error = complex.remainder_scalar(0.5).unwrap_err();
    let caller_line = line!() + 1;
    assert_operator_panic(|| drop(&complex % 0.5), &error, file!());

    PANIC_LOCATION.with(|location| {
        assert_eq!(location.borrow().as_ref().unwrap().1, caller_line);
    });
}
