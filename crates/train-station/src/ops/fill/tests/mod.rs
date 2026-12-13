use std::fmt::Debug;
use std::hash::{Hash, Hasher};

use super::{Fill, FillScalar};
use crate::operation::Operation;
use crate::{
    BackwardOptions, Bf16, Bool, C64, C128, Element, ErrorKind, F16, Tensor, TensorOptions,
};

fn typed_roundtrip<T>(zero: T, one: T, value: T)
where
    T: Element + Debug + PartialEq + Into<FillScalar>,
{
    let options = TensorOptions::new(T::descriptor());
    for shape in [&[0, 3][..], &[][..], &[17][..]] {
        let count: usize = shape.iter().product();
        let ones = Tensor::ones_with(shape, options).unwrap();
        assert_eq!(ones.shape(), shape);
        assert_eq!(ones.to_vec::<T>().unwrap(), vec![one; count]);

        let full = Tensor::full_with(shape, value, options).unwrap();
        assert_eq!(full.to_vec::<T>().unwrap(), vec![value; count]);

        let mut destination = Tensor::full_with(shape, zero, options).unwrap();
        let alias = destination.clone();
        destination.fill_(value).unwrap();
        assert_eq!(destination.shape(), shape);
        assert_eq!(destination.to_vec::<T>().unwrap(), vec![value; count]);
        assert_eq!(alias.to_vec::<T>().unwrap(), vec![zero; count]);
    }

    let base = Tensor::full_with(&[18], zero, options).unwrap();
    let mut offset = base.slice(0, crate::SliceRange::new(1, 18)).unwrap();
    offset.fill_(value).unwrap();
    assert_eq!(offset.to_vec::<T>().unwrap(), vec![value; 17]);
    assert_eq!(base.to_vec::<T>().unwrap(), vec![zero; 18]);

    let base = Tensor::full_with(&[3, 4], zero, options).unwrap();
    let mut transposed = base.transpose(0, 1).unwrap();
    transposed.fill_(value).unwrap();
    assert_eq!(transposed.shape(), &[4, 3]);
    assert_eq!(transposed.to_vec::<T>().unwrap(), vec![value; 12]);
    assert_eq!(base.to_vec::<T>().unwrap(), vec![zero; 12]);
}

#[test]
fn constructors_and_snapshot_fill_cover_all_seventeen_dtypes() {
    typed_roundtrip(0i8, 1, i8::MIN);
    typed_roundtrip(0u8, 1, u8::MAX);
    typed_roundtrip(0i16, 1, i16::MIN);
    typed_roundtrip(0u16, 1, u16::MAX);
    typed_roundtrip(0i32, 1, i32::MIN);
    typed_roundtrip(0u32, 1, u32::MAX);
    typed_roundtrip(0i64, 1, i64::MIN + 1);
    typed_roundtrip(0u64, 1, u64::MAX);
    typed_roundtrip(0i128, 1, i128::MIN + 1);
    typed_roundtrip(0u128, 1, u128::MAX);
    typed_roundtrip(Bool(0), Bool(1), Bool(1));
    typed_roundtrip(0.0f32, 1.0, f32::from_bits(1));
    typed_roundtrip(0.0f64, 1.0, 1.0 + 2.0f64.powi(-40));
    typed_roundtrip(F16(0), F16(0x3c00), F16(1));
    typed_roundtrip(Bf16(0), Bf16(0x3f80), Bf16(1));
    typed_roundtrip(C64::new(0.0, 0.0), C64::new(1.0, 0.0), C64::new(2.5, -7.0));
    typed_roundtrip(
        C128::new(0.0, 0.0),
        C128::new(1.0, 0.0),
        C128::new(1.0 + 2.0f64.powi(-40), -7.0),
    );
}

#[test]
fn scalar_conversion_preserves_destination_and_checks_overflow_before_rebinding() {
    let mut integers = Tensor::from_slice(&[7i64; 3]).unwrap();
    integers.fill_(2.75).unwrap();
    assert_eq!(integers.to_vec::<i64>().unwrap(), [2; 3]);

    let alias = integers.clone();
    let error = integers.fill_(f64::INFINITY).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(integers.to_vec::<i64>().unwrap(), [2; 3]);
    assert_eq!(alias.to_vec::<i64>().unwrap(), [2; 3]);

    let wrapped = Tensor::full_with(&[3], -1i32, TensorOptions::new(&crate::U8_DTYPE)).unwrap();
    assert_eq!(wrapped.to_vec::<u8>().unwrap(), [255; 3]);

    for shape in [&[0][..], &[1][..], &[17][..]] {
        for value in [256.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(Tensor::full_with(shape, value, TensorOptions::new(&crate::U8_DTYPE)).is_err());
        }
        assert!(Tensor::full_with(shape, 128i32, TensorOptions::new(&crate::I8_DTYPE)).is_err());
        assert!(Tensor::full_with(shape, 65505.0, TensorOptions::new(&crate::F16_DTYPE)).is_err());
        assert!(Tensor::full_with(shape, C128::new(1.0, 1.0), TensorOptions::default()).is_err());
        assert!(Tensor::full_with(shape, Bool(2), TensorOptions::new(&crate::BOOL_DTYPE)).is_err());
    }
}

#[test]
fn float_bits_and_legacy_keys_remain_exact() {
    for bits in [0x8000_0000, 1, 0x7f80_0000, 0xff80_0000, 0x7fa1_2345] {
        let value = f32::from_bits(bits);
        let full = Tensor::full_with(&[17], value, TensorOptions::default()).unwrap();
        assert!(
            full.to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|value| value.to_bits() == bits)
        );

        let mut destination = Tensor::zeros(&[17]).unwrap();
        destination.fill_(value).unwrap();
        assert!(
            destination
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|value| value.to_bits() == bits)
        );

        let fill = Fill::new(value);
        assert_eq!(fill.value().to_bits(), bits);
        assert_eq!(
            Fill::key(fill.attributes()).unwrap().as_bytes(),
            bits.to_le_bytes()
        );
    }

    let narrow = FillScalar::from(-0.0f32);
    let wide = FillScalar::from(-0.0f64);
    assert_ne!(narrow, wide);
    let hash = |value: FillScalar| {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    };
    assert_ne!(hash(narrow), hash(wide));
    let options = TensorOptions::new(&crate::F64_DTYPE);
    let result = Tensor::full_with(&[1], -0.0f64, options).unwrap();
    assert_eq!(
        result.to_vec::<f64>().unwrap()[0].to_bits(),
        (-0.0f64).to_bits()
    );
}

#[test]
fn strided_destination_is_packed_without_writing_its_alias() {
    let source = Tensor::from_iter(0..12i64, &[3, 4]).unwrap();
    let mut destination = source.transpose(0, 1).unwrap();
    destination.fill_(i64::MAX).unwrap();
    assert_eq!(destination.shape(), &[4, 3]);
    assert!(destination.layout().is_contiguous());
    assert_eq!(destination.to_vec::<i64>().unwrap(), [i64::MAX; 12]);
    assert_eq!(source.to_vec::<i64>().unwrap(), (0..12).collect::<Vec<_>>());
}

fn zero_gradient<T>(zero: T, one: T, seed_values: [T; 3])
where
    T: Element + Debug + PartialEq + Into<FillScalar>,
{
    let source = Tensor::from_slice(&[one; 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let mut output = source.apply(Fill::new(2.0)).unwrap();
    output.fill_(one).unwrap();

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&seed_values).unwrap()),
            retain: false,
        })
        .unwrap();

    let gradient = source
        .grad()
        .expect("defined zero gradient, not an unused input");
    assert_eq!(gradient.shape(), &[3]);
    assert_eq!(gradient.to_vec::<T>().unwrap(), [zero; 3]);
}

#[test]
fn nonuniform_seed_returns_defined_zero_in_each_differentiable_dtype() {
    zero_gradient(0.0f32, 1.0, [0.5, -3.0, 7.0]);
    zero_gradient(0.0f64, 1.0, [0.5, -3.0, 7.0]);
    zero_gradient(F16(0), F16(0x3c00), [F16(0x3800), F16(0xc200), F16(0x4700)]);
    zero_gradient(
        Bf16(0),
        Bf16(0x3f80),
        [Bf16(0x3f00), Bf16(0xc040), Bf16(0x40e0)],
    );
    zero_gradient(
        C64::new(0.0, 0.0),
        C64::new(1.0, 0.0),
        [C64::new(0.5, -1.0), C64::new(-3.0, 2.0), C64::new(7.0, 0.0)],
    );
    zero_gradient(
        C128::new(0.0, 0.0),
        C128::new(1.0, 0.0),
        [
            C128::new(0.5, -1.0),
            C128::new(-3.0, 2.0),
            C128::new(7.0, 0.0),
        ],
    );
}

#[test]
fn requested_zero_gradient_skips_an_unrequested_destination_without_a_seed() {
    use crate::gradtrack::{Differentiation, RequestedInputs, RequestedVjp};

    let requested = Fill::REQUESTED.unwrap();
    let fill = Fill::new(1.0);
    let request = RequestedVjp::new(RequestedInputs::from_ordinals(&[]), &[], &[]);

    assert!(
        (requested.vjp)(fill.attributes(), request)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn forced_scalar_fill_covers_all_dtypes_offsets_and_tails() {
    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(crate::kernel::DispatchMode::force(
            "fill_cpu_scalar",
            "1.0.0",
        ))
        .build()
        .unwrap();
    runtime.enter(constructors_and_snapshot_fill_cover_all_seventeen_dtypes);
}
