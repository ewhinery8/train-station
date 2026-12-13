//! The in-load conversion has the explicit F32 conversion's bits, including extreme integers.

use std::fmt::Debug;

use train_station::operation::{InferredOutputs, Operation, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::{
    Bool, Element, ErrorKind, F32_DTYPE, GeluApproximation, SliceRange, Tensor, TensorError,
};

type Functional = fn(&Tensor) -> Result<Tensor, TensorError>;
type InPlace = fn(&mut Tensor) -> Result<(), TensorError>;

const OPERATIONS: [(&str, Functional, InPlace); 24] = [
    ("sqrt", Tensor::sqrt, Tensor::sqrt_),
    ("rsqrt", Tensor::rsqrt, Tensor::rsqrt_),
    ("exp", Tensor::exp, Tensor::exp_),
    ("exp2", Tensor::exp2, Tensor::exp2_),
    ("expm1", Tensor::expm1, Tensor::expm1_),
    ("log", Tensor::log, Tensor::log_),
    ("log2", Tensor::log2, Tensor::log2_),
    ("log10", Tensor::log10, Tensor::log10_),
    ("log1p", Tensor::log1p, Tensor::log1p_),
    ("sin", Tensor::sin, Tensor::sin_),
    ("cos", Tensor::cos, Tensor::cos_),
    ("tan", Tensor::tan, Tensor::tan_),
    ("asin", Tensor::asin, Tensor::asin_),
    ("acos", Tensor::acos, Tensor::acos_),
    ("atan", Tensor::atan, Tensor::atan_),
    ("sinh", Tensor::sinh, Tensor::sinh_),
    ("cosh", Tensor::cosh, Tensor::cosh_),
    ("tanh", Tensor::tanh, Tensor::tanh_),
    ("asinh", Tensor::asinh, Tensor::asinh_),
    ("acosh", Tensor::acosh, Tensor::acosh_),
    ("atanh", Tensor::atanh, Tensor::atanh_),
    ("erf", Tensor::erf, Tensor::erf_),
    ("erfc", Tensor::erfc, Tensor::erfc_),
    ("sigmoid", Tensor::sigmoid, Tensor::sigmoid_),
];

fn assert_same(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");

    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()),
            "{label} at {index}: {actual:?}, expected {expected:?}"
        );
    }
}

fn check_conversion<T: Element + Debug + PartialEq>(values: &[T], converted: &[f32]) {
    let input = Tensor::from_slice(values).unwrap();
    let explicit = Tensor::from_slice(converted).unwrap();

    macro_rules! direct {
        ($($operation:ident: $method:ident),+ $(,)?) => {$(
            let specs = [TensorSpec::new(T::descriptor().identity(), input.layout(), CPU_DEVICE)];
            let InferredOutputs::One(output) = train_station::ops::$operation::infer(&(), &specs).unwrap() else {
                panic!("one unary output");
            };
            assert_eq!(output.dtype, F32_DTYPE.identity(), stringify!($method));
            assert_eq!(output.shape(), input.shape(), stringify!($method));
            assert_same(
                &input.apply(train_station::ops::$operation).unwrap().to_vec::<f32>().unwrap(),
                &explicit.$method().unwrap().to_vec::<f32>().unwrap(),
                stringify!($method),
            );
        )+};
    }

    direct!(
        Sin: sin, Cos: cos, Tan: tan, Asin: asin, Acos: acos, Atan: atan,
        Sinh: sinh, Cosh: cosh, Tanh: tanh, Asinh: asinh, Acosh: acosh, Atanh: atanh,
        Erf: erf, Erfc: erfc, Sigmoid: sigmoid,
    );

    assert_eq!(
        input
            .clone()
            .requires_grad(true)
            .expect_err("integer gradient")
            .kind(),
        ErrorKind::Dtype
    );

    for refused in [
        input.silu(),
        input.gelu(GeluApproximation::Erf),
        input.gelu(GeluApproximation::Tanh),
        input.leaky_relu(0.5),
    ] {
        assert_eq!(
            refused.expect_err("integer activation").kind(),
            ErrorKind::Dtype
        );
    }

    for (name, apply, apply_in_place) in OPERATIONS {
        let output = apply(&input).unwrap();
        assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{name}");
        assert_same(
            &output.to_vec::<f32>().unwrap(),
            &apply(&explicit).unwrap().to_vec::<f32>().unwrap(),
            name,
        );

        let mut target = input.clone();
        assert_eq!(
            apply_in_place(&mut target)
                .expect_err("integer target")
                .kind(),
            ErrorKind::Dtype,
            "{name}"
        );
        assert_eq!(target.dtype().identity(), T::descriptor().identity());
        assert_eq!(target.to_vec::<T>().unwrap(), values, "{name}");

        assert_eq!(
            output
                .sum()
                .unwrap()
                .backward()
                .expect_err("untracked integer input")
                .kind(),
            ErrorKind::Gradient,
            "{name}"
        );
    }
}

#[test]
fn every_integer_width_and_bool_use_the_explicit_f32_conversion() {
    macro_rules! signed {
        ($($integer:ty),+ $(,)?) => {$(
            let values: [$integer; 8] = [<$integer>::MIN, <$integer>::MIN + 1, -1, 0, 1, 2, <$integer>::MAX - 1, <$integer>::MAX];
            check_conversion(&values, &values.map(|value| value as f32));
        )+};
    }
    macro_rules! unsigned {
        ($($integer:ty),+ $(,)?) => {$(
            let values: [$integer; 8] = [0, 1, 2, 3, 7, 31, <$integer>::MAX - 1, <$integer>::MAX];
            check_conversion(&values, &values.map(|value| value as f32));
        )+};
    }
    signed!(i8, i16, i32, i64, i128);
    unsigned!(u8, u16, u32, u64, u128);

    let ties = [
        16_777_215_i32,
        16_777_216,
        16_777_217,
        16_777_219,
        -16_777_217,
    ];
    check_conversion(&ties, &ties.map(|value| value as f32));
    check_conversion(&[Bool(0), Bool(1)], &[0.0, 1.0]);
}

#[test]
fn tails_offsets_transposes_and_empty_shapes_keep_promotion_bits() {
    let values: Vec<i32> = (0..34).map(|index| index - 17).collect();
    let packed = Tensor::from_slice(&values).unwrap();

    for (name, apply, _) in OPERATIONS {
        let expected = apply(&packed).unwrap().to_vec::<f32>().unwrap();

        for length in 0..=33 {
            let prefix = packed.slice(0, SliceRange::new(0, length)).unwrap();
            assert_same(
                &apply(&prefix).unwrap().to_vec::<f32>().unwrap(),
                &expected[..length],
                name,
            );
            let offset = packed.slice(0, SliceRange::new(1, length + 1)).unwrap();
            assert_same(
                &apply(&offset).unwrap().to_vec::<f32>().unwrap(),
                &expected[1..length + 1],
                name,
            );
        }

        let transposed = packed.reshape(&[2, 17]).unwrap().transpose(0, 1).unwrap();
        let wanted: Vec<_> = (0..17)
            .flat_map(|index| [expected[index], expected[17 + index]])
            .collect();
        assert_same(
            &apply(&transposed).unwrap().to_vec::<f32>().unwrap(),
            &wanted,
            name,
        );

        let empty = Tensor::from_iter(std::iter::empty::<i32>(), &[2, 0, 3]).unwrap();
        let output = apply(&empty).unwrap();
        assert_eq!(output.shape(), [2, 0, 3], "{name}");
        assert_eq!(output.dtype().identity(), F32_DTYPE.identity(), "{name}");
        assert!(output.to_vec::<f32>().unwrap().is_empty());
    }
}
