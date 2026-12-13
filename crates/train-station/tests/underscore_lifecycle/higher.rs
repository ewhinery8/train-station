//! Higher-order orders: which `create_graph` requests the supported operations accept and
//! which refuse (no callback, constant derivative), with the history kept after a refusal.
use train_station::GradientOptions;

use crate::common::*;

fn options(create_graph: bool) -> GradientOptions {
    GradientOptions::new().with_create_graph(create_graph)
}

type Op = (&'static str, fn(&Tensor) -> Result<Tensor, TensorError>);

fn derivative(output: &Tensor, input: &Tensor, create_graph: bool) -> Result<Tensor, TensorError> {
    Ok(
        Tensor::gradients(&[output], &[input], options(create_graph))?
            .remove(0)
            .expect("a gradient"),
    )
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

fn assert_close(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (got, want) in got.iter().zip(want) {
        assert!(
            (got - want).abs() <= 1e-5 * want.abs().max(1.0),
            "{label}: {got} against {want}"
        );
    }
}

const POINT: [f32; 2] = [0.5, 1.5];

/// Operations with a higher-order callback differentiate through `create_graph` at every
/// order: first and second requests record, the plain third request matches the closed form
/// (`None`: the second derivative is constant, so it has no history to differentiate), and
/// the original output still runs a real pass afterwards with no slot published meanwhile.
#[test]
fn orders_through_supported_operations_match_the_closed_forms() {
    type Row = (Op, [f32; 2], [f32; 2], Option<[f32; 2]>);

    let exps = [0.5f32.exp(), 1.5f32.exp()];
    let ops: Vec<Row> = vec![
        (("square", |x| x.square()), [1.0, 3.0], [2.0, 2.0], None),
        (("exp", |x| x.exp()), exps, exps, Some(exps)),
        (("mul_self", |x| x.mul(x)), [1.0, 3.0], [2.0, 2.0], None),
        (
            ("div_self", |x| plain(&[1.0, 1.0]).div(x)),
            [-4.0, -1.0 / 2.25],
            [16.0, 2.0 / 3.375],
            Some([-96.0, -6.0 / 5.0625]),
        ),
        (
            ("cube", |x| x.square()?.mul(x)),
            [0.75, 6.75],
            [3.0, 9.0],
            Some([6.0, 6.0]),
        ),
    ];

    for ((name, op), first, second, third) in ops {
        let x = leaf(&POINT);
        let y = op(&x).unwrap().sum().unwrap();
        let derived = derivative(&y, &x, true).unwrap();

        assert_close(&values(&derived), &first, name);
        let total = derived.sum().unwrap();
        assert_close(
            &values(&derivative(&total, &x, false).unwrap()),
            &second,
            name,
        );

        let again = derivative(&total, &x, true).unwrap();
        assert_close(&values(&again), &second, name);

        let last = derivative(&again.sum().unwrap(), &x, false);
        match third {
            Some(third) => assert_close(&values(&last.unwrap()), &third, name),
            None => assert_eq!(kind(last), ErrorKind::Gradient, "{name} third order"),
        }
        assert!(x.grad().is_none(), "{name}");

        // The original output still runs a real pass afterwards.
        y.backward().unwrap();
        assert_close(&values(&x.grad().unwrap()), &first, name);
    }
}

/// One tracked operand against an untracked broadcast constant: its own save is
/// metadata-only, and `mul`/`div` read only its dtype from it. Both orders match the closed
/// form.
#[test]
fn a_tracked_operand_against_an_untracked_constant_supports_two_orders() {
    let ops: Vec<(Op, [f32; 2], [f32; 2])> = vec![
        (
            ("times", |x| x.square()?.mul(&plain(&[2.0]))),
            [2.0, 6.0],
            [4.0, 4.0],
        ),
        (
            ("over", |x| x.square()?.div(&plain(&[2.0]))),
            [0.5, 1.5],
            [1.0, 1.0],
        ),
    ];

    for ((name, op), first, second) in ops {
        let x = leaf(&POINT);
        let y = op(&x).unwrap().sum().unwrap();
        let derived = derivative(&y, &x, true).unwrap();

        assert_close(&values(&derived), &first, name);
        let total = derived.sum().unwrap();
        assert_close(
            &values(&derivative(&total, &x, false).unwrap()),
            &second,
            name,
        );

        assert!(x.grad().is_none(), "{name}");
    }
}

/// An operation without a higher-order callback is first-order only: `create_graph` is a
/// `Gradient` refusal, the plain first derivative works and the history survives.
#[test]
fn operations_without_a_higher_callback_refuse_create_graph_but_differentiate_once() {
    let ops: Vec<Op> = vec![
        ("sin", |x| x.sin()),
        ("tanh", |x| x.tanh()),
        ("relu", |x| x.relu()),
        ("log", |x| x.log()),
        ("sqrt", |x| x.sqrt()),
        ("sigmoid", |x| x.sigmoid()),
        ("abs", |x| x.abs()),
        ("pow", |x| x.pow(&plain(&[3.0, 3.0]))),
    ];

    for (name, op) in ops {
        let x = leaf(&POINT);
        let y = op(&x).unwrap().sum().unwrap();

        assert_eq!(
            kind(derivative(&y, &x, true)),
            ErrorKind::Gradient,
            "{name}"
        );

        let once = derivative(&y, &x, false).unwrap();
        y.backward().unwrap();
        assert_eq!(values(&once), values(&x.grad().unwrap()), "{name}");
    }
}

/// A constant first derivative has no history to differentiate again.
#[test]
fn a_constant_first_derivative_has_nothing_to_differentiate() {
    let x = leaf(&POINT);
    let y = x.neg().unwrap().sum().unwrap();
    let first = derivative(&y, &x, true).unwrap();
    assert_eq!(values(&first), [-1.0, -1.0]);
    assert_eq!(
        kind(derivative(&first.sum().unwrap(), &x, false)),
        ErrorKind::Gradient
    );
}
