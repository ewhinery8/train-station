//! The underscore forms, views, prefixes, empty inputs and in-place gradient state.

use super::{
    BackwardOptions, ErrorKind, GeluApproximation, SliceRange, Tensor, TensorError, VALUES, floats,
    gradient_of, no_grad, tensor, tracked, value_of,
};

type Functional = Box<dyn Fn(&Tensor) -> Result<Tensor, TensorError>>;
type InPlace = Box<dyn Fn(&mut Tensor) -> Result<(), TensorError>>;

/// A functional form and its underscore form with the same attributes.
fn forms() -> Vec<(&'static str, Functional, InPlace)> {
    vec![
        (
            "gelu erf",
            Box::new(|t| t.gelu(GeluApproximation::Erf)),
            Box::new(|t| t.gelu_(GeluApproximation::Erf)),
        ),
        (
            "gelu tanh",
            Box::new(|t| t.gelu(GeluApproximation::Tanh)),
            Box::new(|t| t.gelu_(GeluApproximation::Tanh)),
        ),
        (
            "leaky_relu",
            Box::new(|t| t.leaky_relu(0.25)),
            Box::new(|t| t.leaky_relu_(0.25)),
        ),
        (
            "leaky_relu negative slope",
            Box::new(|t| t.leaky_relu(-0.5)),
            Box::new(|t| t.leaky_relu_(-0.5)),
        ),
        (
            "clamp",
            Box::new(|t| t.clamp(-1.0, 1.0)),
            Box::new(|t| t.clamp_(-1.0, 1.0)),
        ),
    ]
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// A grid free of NaN, whose bits are comparable exactly.
fn finite_grid() -> Vec<f32> {
    floats(VALUES).into_iter().filter(|v| !v.is_nan()).collect()
}

/// An underscore form publishes the functional form's exact bits and differentiates through its
/// snapshot like the functional form, including `leaky_relu_` at a negative slope, whose
/// backward LibTorch refuses (the in-place result cannot recover the sign of the input) and
/// which here saves the input and succeeds.
#[test]
fn in_place_forms_equal_the_functional_forms() {
    let values = finite_grid();
    let width = values.len();

    for (name, apply, in_place) in forms() {
        let wanted = apply(&tensor(&values, &[width])).unwrap();
        let mut target = tensor(&values, &[width]);
        in_place(&mut target).unwrap();

        assert_eq!(
            bits(&target.to_vec::<f32>().unwrap()),
            bits(&wanted.to_vec::<f32>().unwrap()),
            "{name}: value"
        );

        let source = tracked(&values);
        let mut live = source.mul(&Tensor::scalar(1.0_f32).unwrap()).unwrap();
        in_place(&mut live).unwrap();
        live.backward_with(
            BackwardOptions::new()
                .with_seed(tensor(&vec![1.5; width], &[width]))
                .with_retain(false),
        )
        .unwrap();

        let direct = gradient_of(&|t| apply(t).unwrap(), &values, 1.5);
        assert_eq!(
            bits(&source.grad().unwrap().to_vec::<f32>().unwrap()),
            bits(&direct),
            "{name}: gradient"
        );
    }
}

/// Rank nine, a transposed view and an offset slice read like the contiguous grid, and empty
/// shapes give empty values and zero-length gradients.
#[test]
fn views_prefixes_and_empty_inputs_follow_the_grid() {
    let values = finite_grid();
    let width = values.len();

    for (name, apply, _) in forms() {
        let wanted = bits(&value_of(&|t| apply(t).unwrap(), &values));
        let nine = [width, 1, 1, 1, 1, 1, 1, 1, 1];
        let output = apply(&tensor(&values, &nine)).unwrap();
        assert_eq!(output.shape(), nine, "{name}");
        assert_eq!(
            bits(&output.to_vec::<f32>().unwrap()),
            wanted,
            "{name} rank nine"
        );

        let column = tensor(&values, &[1, width]).requires_grad(true).unwrap();
        let output = apply(&column.transpose(0, 1).unwrap()).unwrap();

        assert_eq!(
            bits(&output.to_vec::<f32>().unwrap()),
            wanted,
            "{name} transposed"
        );

        output.sum().unwrap().backward().unwrap();
        assert_eq!(column.grad().unwrap().shape(), [1, width], "{name}");

        let padded: Vec<f32> = std::iter::once(7.0).chain(values.iter().copied()).collect();
        let base = tensor(&padded, &[width + 1]);
        let window = base.slice(0, SliceRange::new(1, width + 1)).unwrap();

        assert_eq!(
            bits(&apply(&window).unwrap().to_vec::<f32>().unwrap()),
            wanted,
            "{name} offset"
        );

        for shape in [&[0_usize][..], &[2, 0, 3], &[0, 1]] {
            let empty = tensor(&[], shape).requires_grad(true).unwrap();
            let output = apply(&empty).unwrap();

            assert_eq!(output.shape(), shape, "{name} {shape:?}");
            assert!(output.to_vec::<f32>().unwrap().is_empty());

            output.sum().unwrap().backward().unwrap();
            assert_eq!(empty.grad().unwrap().shape(), shape, "{name} {shape:?}");
        }
    }
}

/// A tracked leaf is refused for an in-place update (LibTorch: "a leaf Variable that requires grad
/// is being used in an in-place operation") and accepted under `no_grad`; an unsigned integer is
/// refused by kind and leaves the handle unchanged.
#[test]
fn in_place_leaf_and_dtype_gradient_state() -> Result<(), TensorError> {
    for (name, apply, in_place) in forms() {
        let mut leaf = tracked(&[0.5, 1.5]);

        assert_eq!(
            in_place(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{name}"
        );
        assert_eq!(leaf.to_vec::<f32>()?, [0.5, 1.5], "{name}");

        let wanted = apply(&tensor(&[0.5, 1.5], &[2]))?.to_vec::<f32>()?;

        {
            let _guard = no_grad();
            in_place(&mut leaf)?;
        }

        assert_eq!(
            bits(&leaf.to_vec::<f32>()?),
            bits(&wanted),
            "{name} no_grad"
        );

        let mut unsigned = Tensor::from_slice(&[1_u16, 1])?;
        assert_eq!(
            in_place(&mut unsigned).err().map(|error| error.kind()),
            Some(ErrorKind::Dtype),
            "{name}"
        );
        assert_eq!(unsigned.to_vec::<u16>()?, [1, 1], "{name}");
    }

    Ok(())
}
