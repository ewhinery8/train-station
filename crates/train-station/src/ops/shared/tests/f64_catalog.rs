//! The registered F64 domain and representative accepted and rejected calls.

use crate::dtype::F64_DTYPE;
use crate::tensor::Tensor;

#[test]
fn only_the_documented_operations_accept_f64() {
    let runtime = crate::default_runtime().expect("runtime");
    let mut names: Vec<&str> = runtime
        .catalog()
        .operations()
        .iter()
        // Zero-input constructors have no input dtype domain; their captured
        // attributes determine the output dtype and the kernel checks it.
        .filter(|operation| operation.input_arity() != crate::operation::Arity::Exact(0))
        .filter(|operation| operation.domain().dtypes.permits(F64_DTYPE.identity()))
        .map(|operation| operation.identity().name)
        .collect();
    names.sort_unstable();

    assert_eq!(
        names,
        [
            "abs",
            "acos",
            "acosh",
            "add",
            "add_scalar",
            "addcdiv",
            "addcmul",
            "all",
            "any",
            "argmax",
            "argmin",
            "asin",
            "asinh",
            "atan",
            "atan2",
            "atanh",
            "attention_mask_scores",
            "attention_safe_softmax",
            "attention_value_product",
            "bmm",
            "cast",
            "cast_f64_to_f32",
            "clamp",
            "compact",
            "concatenate",
            "conv1d",
            "conv1d_adjoint",
            "conv2d",
            "conv2d_adjoint",
            "copy_f64",
            "cos",
            "cosh",
            "cross_entropy",
            "cumprod",
            "cumprod_dtype",
            "cumsum",
            "cumsum_dtype",
            "div",
            "div_floor",
            "div_scalar",
            "div_trunc",
            "eq",
            "erf",
            "erfc",
            "exp",
            "exp2",
            "expm1",
            "fill",
            "fmod",
            "fmod_scalar",
            "gather",
            "ge",
            "gelu",
            "gt",
            "index_select",
            "isfinite",
            "isinf",
            "isnan",
            "layer_norm",
            "le",
            "leaky_relu",
            "lerp",
            "linear",
            "log",
            "log10",
            "log1p",
            "log2",
            "log_softmax",
            "log_softmax_dtype",
            "logaddexp",
            "logical_and",
            "logical_not",
            "logical_or",
            "logsumexp",
            "lt",
            "masked_fill",
            "masked_scatter",
            "masked_select",
            "matmul",
            "max",
            "max_all",
            "max_dim",
            "maximum",
            "mean",
            "mean_dtype",
            "min",
            "min_all",
            "min_dim",
            "minimum",
            "mul",
            "mul_scalar",
            "ne",
            "neg",
            "norm",
            "norm_dtype",
            "pow",
            "pow_scalar",
            "product",
            "product_dtype",
            "reciprocal",
            "relu",
            "remainder",
            "remainder_scalar",
            "rms_norm",
            "rsqrt",
            "scatter",
            "scatter_add",
            "set_index",
            "sigmoid",
            "sign",
            "silu",
            "sin",
            "sinh",
            "softmax",
            "softmax_dtype",
            "sqrt",
            "square",
            "stack",
            "std",
            "sub",
            "sub_scalar",
            "sum",
            "sum_dims",
            "sum_dtype",
            "tan",
            "tanh",
            "var",
            "where_cond",
        ]
    );
}

#[test]
fn f64_arithmetic_and_reductions_preserve_dtype_and_bitwise_ops_reject_it() {
    let wide = Tensor::from_iter([1.0f64, 2.0, 3.0, 4.0], &[2, 2]).expect("wide");
    let other = Tensor::from_iter([1.0f64, 2.0, 3.0, 4.0], &[2, 2]).expect("other");

    for output in [wide.softmax(-1), wide.log_softmax(-1)] {
        let output = output.expect("F64 row normalization");
        assert_eq!(output.dtype(), &F64_DTYPE);
        assert_eq!(output.shape(), wide.shape());
    }

    let batched = wide.reshape(&[1, 2, 2]).expect("batched F64");
    let projected = batched.bmm(&batched).expect("F64 batched projection");
    assert_eq!(projected.dtype(), &F64_DTYPE);
    assert_eq!(projected.shape(), batched.shape());
    let original = &[1.0, 2.0, 3.0, 4.0][..];
    for (output, expected) in [
        (wide.maximum(&other), original),
        (wide.mean(), &[2.5]),
        (wide.minimum(&other), original),
        (wide.product(), &[24.0]),
    ] {
        let output = output.unwrap();
        assert_eq!(output.dtype(), &F64_DTYPE);
        assert_eq!(output.to_vec::<f64>().unwrap(), expected);
    }

    let refused = [
        ("bitwise_and", wide.bitwise_and(&other)),
        ("bitwise_or", wide.bitwise_or(&other)),
        ("bitwise_xor", wide.bitwise_xor(&other)),
        ("bitwise_not", wide.bitwise_not()),
    ];

    for (name, result) in refused {
        let error = result
            .err()
            .unwrap_or_else(|| panic!("{name} accepted f64"));
        assert_eq!(error.kind(), crate::ErrorKind::Dtype, "{name}");
    }
}

#[test]
fn the_six_comparisons_accept_f64_and_return_bool() {
    use crate::dtype::Bool;

    let left = Tensor::from_slice(&[1.0f64, 2.0, f64::NAN, 0.0, -0.0]).expect("left");
    let right = Tensor::from_slice(&[1.0f64, 3.0, f64::NAN, -0.0, 0.0]).expect("right");

    let bools = |tensor: Tensor| -> Vec<u8> {
        assert_eq!(tensor.dtype().identity(), crate::BOOL_DTYPE.identity());
        tensor
            .to_vec::<Bool>()
            .expect("bool")
            .iter()
            .map(|flag| flag.0)
            .collect()
    };

    assert_eq!(bools(left.eq(&right).expect("eq")), [1, 0, 0, 1, 1]);
    assert_eq!(bools(left.ne(&right).expect("ne")), [0, 1, 1, 0, 0]);
    assert_eq!(bools(left.lt(&right).expect("lt")), [0, 1, 0, 0, 0]);
    assert_eq!(bools(left.le(&right).expect("le")), [1, 1, 0, 1, 1]);
    assert_eq!(bools(left.gt(&right).expect("gt")), [0, 0, 0, 0, 0]);
    assert_eq!(bools(left.ge(&right).expect("ge")), [1, 0, 0, 1, 1]);
}
