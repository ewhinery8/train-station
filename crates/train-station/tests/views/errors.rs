//! Common boundary failures identify the operation, values and violated rule.

use train_station::{
    BackwardOptions, Bool, BuiltinCpuProvider, ErrorKind, Runtime, SliceRange, Tensor, TensorError,
};

fn contains(error: &TensorError, kind: ErrorKind, fragments: &[&str]) {
    assert_eq!(error.kind(), kind);
    for fragment in fragments {
        assert!(
            error.message().contains(fragment),
            "{error}: missing {fragment}"
        );
    }
}

#[test]
fn reshape_error_names_both_shapes_and_element_counts() {
    let input = Tensor::zeros(&[2, 3]).unwrap();
    let error = input.reshape(&[4, 2]).expect_err("wrong element count");
    contains(
        &error,
        ErrorKind::Shape,
        &[
            "reshape",
            "[2, 3]",
            "6 elements",
            "[4, 2]",
            "8 elements",
            "must match",
        ],
    );
}

#[test]
fn view_dimension_errors_name_operation_dimension_and_range() {
    let input = Tensor::zeros(&[2, 3]).unwrap();
    for (operation, result, dimension, range) in [
        ("transpose", input.transpose(-3, 0), "-3", "[-2, 2)"),
        ("permute", input.permute(&[0, 2]), "2", "[-2, 2)"),
        ("squeeze", input.squeeze(Some(2)), "2", "[-2, 2)"),
        ("unsqueeze", input.unsqueeze(3), "3", "[-3, 3)"),
        ("flatten", input.flatten(-3, -1), "-3", "[-2, 2)"),
        ("flatten", input.flatten(0, 2), "2", "[-2, 2)"),
        ("narrow", input.narrow(2, 0, 1), "2", "[-2, 2)"),
        (
            "slice",
            input.slice(-3, SliceRange::new(0, 1)),
            "-3",
            "[-2, 2)",
        ),
    ] {
        let error = result.expect_err("invalid dimension");
        contains(&error, ErrorKind::Index, &[operation, dimension, range]);
    }
}

#[test]
fn shared_shape_errors_name_helper_and_offending_values() {
    use train_station::operation::shape::{broadcast_dim, broadcast_shapes, wrap_dim};

    let error = broadcast_dim(2, 3).expect_err("incompatible extents");
    contains(
        &error,
        ErrorKind::Shape,
        &["broadcast_dim", "2 and 3", "equal or one must be 1"],
    );

    let error = broadcast_shapes(&[&[2, 3], &[4, 2]]).expect_err("incompatible shapes");
    contains(
        &error,
        ErrorKind::Shape,
        &["broadcast_shapes", "[2, 3]", "[4, 2]"],
    );

    let error = wrap_dim(-2, 0).expect_err("invalid scalar dimension");
    contains(
        &error,
        ErrorKind::Index,
        &["wrap_dim", "dimension -2", "[-1, 1)"],
    );
}

#[test]
fn broadcast_and_matmul_errors_name_operation_and_both_shapes() {
    let left = Tensor::zeros(&[2, 3]).unwrap();
    let right = Tensor::zeros(&[4, 2]).unwrap();
    let error = left.add(&right).expect_err("invalid broadcast");
    contains(
        &error,
        ErrorKind::Shape,
        &["add", "[2, 3]", "[4, 2]", "broadcast"],
    );

    let error = left.matmul(&right).expect_err("invalid contraction");
    contains(
        &error,
        ErrorKind::Shape,
        &[
            "matmul",
            "[2, 3]",
            "[4, 2]",
            "dimensions 3 and 4",
            "must match",
        ],
    );

    let scalar = Tensor::scalar(1.0f32).unwrap();
    let error = scalar.matmul(&right).expect_err("invalid rank");
    contains(
        &error,
        ErrorKind::Shape,
        &["matmul", "[]", "[4, 2]", "at least 1D"],
    );
}

#[test]
fn pow_dtype_error_names_operation_and_both_operand_dtypes() {
    let left = Tensor::from_slice(&[Bool(1)]).unwrap();
    let right = Tensor::from_slice(&[Bool(0)]).unwrap();
    let error = left.pow(&right).expect_err("Bool power is unsupported");
    contains(
        &error,
        ErrorKind::Dtype,
        &[
            "pow",
            "input 0",
            "input 1",
            left.dtype().name(),
            right.dtype().name(),
            "not two Bools",
        ],
    );
}

#[test]
fn mixed_runtime_error_names_operation_and_offending_operand() {
    let first = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let second = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let left = first.enter(|| Tensor::zeros(&[2, 3]).unwrap());
    let right = second.enter(|| Tensor::zeros(&[3]).unwrap());
    let error = left.add(&right).expect_err("different runtime owners");
    contains(
        &error,
        ErrorKind::Execution,
        &[
            "add",
            "input 1",
            "different runtimes",
            "[2, 3]",
            "[3]",
            "share one runtime",
        ],
    );
}

#[test]
fn backward_errors_name_output_and_seed_values() {
    let output = Tensor::zeros(&[2, 3]).unwrap().requires_grad(true).unwrap();
    let error = output.backward().expect_err("explicit seed required");
    contains(
        &error,
        ErrorKind::Gradient,
        &["backward", "[2, 3]", output.dtype().name(), "rank-0"],
    );

    let seed = Tensor::zeros(&[3, 2]).unwrap();
    let error = output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .expect_err("seed shape must match");
    contains(
        &error,
        ErrorKind::Shape,
        &["backward", "[3, 2]", "[2, 3]", "must match"],
    );

    let seed = Tensor::from_iter([0.0f64; 6], &[2, 3]).unwrap();
    let seed_dtype = seed.dtype().name().to_owned();
    let error = output
        .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
        .expect_err("seed dtype must match");
    contains(
        &error,
        ErrorKind::Dtype,
        &["backward", &seed_dtype, output.dtype().name(), "must match"],
    );
}
