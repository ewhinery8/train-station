//! Public snapshot-copy broadcast, conversion, alias and gradient contracts.

use crate::dtype::{Bf16, Bool, C64, C128, F16, F64_DTYPE, NumericKind};
use crate::error::ErrorKind;
use crate::tensor::Tensor;

#[test]
fn every_dtype_pair_copies_broadcast_values_scalars_and_empty_outputs() {
    for source_kind in NumericKind::ALL {
        let source = Tensor::from_slice(&[0u8, 1])
            .unwrap()
            .cast(source_kind.dtype())
            .unwrap();
        let scalar = Tensor::from_slice(&[1u8])
            .unwrap()
            .reshape(&[])
            .unwrap()
            .cast(source_kind.dtype())
            .unwrap();

        for target_kind in NumericKind::ALL {
            let mut target = Tensor::zeros_for(&[2, 2], target_kind.dtype()).unwrap();
            target.copy_(&source).unwrap();
            assert_eq!(target.dtype().identity(), target_kind.dtype().identity());
            assert_eq!(target.shape(), &[2, 2]);
            assert!(target.layout().is_contiguous());
            assert_eq!(
                target.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                [0.0, 1.0, 0.0, 1.0],
                "{source_kind:?} to {target_kind:?}"
            );

            target.copy_(&scalar).unwrap();
            assert_eq!(
                target.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap(),
                [1.0; 4]
            );

            let mut empty = Tensor::zeros_for(&[0, 2], target_kind.dtype()).unwrap();
            empty.copy_(&source).unwrap();
            assert_eq!(empty.shape(), &[0, 2]);
            assert_eq!(empty.numel(), 0);
        }
    }
}

#[test]
fn same_dtype_f64_and_complex_copies_preserve_nonfinite_encodings() {
    let bits = [
        0x8000_0000_0000_0000,
        1,
        0x7ff8_0000_0000_1234,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
    ];

    let source = Tensor::from_iter(bits.map(f64::from_bits), &[5]).unwrap();
    let mut target = Tensor::from_slice(&[0.0f64; 5]).unwrap();
    target.copy_(&source).unwrap();
    assert_eq!(
        target
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .map(f64::to_bits)
            .collect::<Vec<_>>(),
        bits
    );

    let values = bits.map(|word| C128::new(f64::from_bits(word), f64::from_bits(word ^ (1 << 63))));
    let source = Tensor::from_slice(&values).unwrap();
    let mut target = Tensor::from_slice(&[C128::new(0.0, 0.0); 5]).unwrap();
    target.copy_(&source).unwrap();

    for (actual, expected) in target.to_vec::<C128>().unwrap().iter().zip(values) {
        assert_eq!(actual.re.to_bits(), expected.re.to_bits());
        assert_eq!(actual.im.to_bits(), expected.im.to_bits());
    }
}

#[test]
fn half_and_complex_offset_broadcast_copies_preserve_encoded_bits() {
    macro_rules! half_copy {
        ($element:ident, $words:expr) => {
            let words = $words;
            let values = words.map($element);
            let base = Tensor::from_slice(&values).unwrap();
            let source = base.slice(0, crate::SliceRange::new(1, 6)).unwrap();
            let mut target = Tensor::from_slice(&[$element(0); 10])
                .unwrap()
                .reshape(&[2, 5])
                .unwrap();

            target.copy_(&source).unwrap();
            assert_eq!(target.to_vec::<$element>().unwrap(), values[1..].repeat(2));
            assert_eq!(base.to_vec::<$element>().unwrap(), values);
        };
    }

    half_copy!(F16, [0, 0x8000, 1, 0x7d01, 0x7c00, 0xfc00]);
    half_copy!(Bf16, [0, 0x8000, 1, 0x7f81, 0x7f80, 0xff80]);

    let words = [0x8000_0000, 1, 0x7f80_0001, 0x7f80_0000, 0xff80_0000];
    let values = words.map(|word| C64::new(f32::from_bits(word), f32::from_bits(word ^ (1 << 31))));
    let source = Tensor::from_slice(&values).unwrap();
    let mut target = Tensor::from_slice(&[C64::new(0.0, 0.0); 10])
        .unwrap()
        .reshape(&[2, 5])
        .unwrap();

    target.copy_(&source).unwrap();

    for (index, value) in target.to_vec::<C64>().unwrap().iter().enumerate() {
        assert_eq!(value.re.to_bits(), words[index % 5]);
        assert_eq!(value.im.to_bits(), words[index % 5] ^ (1 << 31));
    }
}

#[test]
fn overlapping_offset_views_rebind_without_changing_siblings() {
    let base = Tensor::from_slice(&[1i64, 2, 3, 4, 5]).unwrap();
    let mut target = base.slice(0, crate::SliceRange::new(1, 5)).unwrap();
    let sibling = target.clone();
    let source = base.slice(0, crate::SliceRange::new(0, 4)).unwrap();
    target.copy_(&source).unwrap();
    assert_eq!(target.to_vec::<i64>().unwrap(), [1, 2, 3, 4]);
    assert_eq!(sibling.to_vec::<i64>().unwrap(), [2, 3, 4, 5]);
    assert_eq!(base.to_vec::<i64>().unwrap(), [1, 2, 3, 4, 5]);

    let source = target.clone();
    target.copy_(&source).unwrap();
    assert_eq!(target.to_vec::<i64>().unwrap(), [1, 2, 3, 4]);
}

#[test]
fn conversion_truncates_wraps_and_tests_both_complex_components_for_bool() {
    let mut integers = Tensor::from_slice(&[0i32; 3]).unwrap();
    integers
        .copy_(&Tensor::from_slice(&[1.75f64, -2.75, 3.5]).unwrap())
        .unwrap();
    assert_eq!(integers.to_vec::<i32>().unwrap(), [1, -2, 3]);

    let mut narrow = Tensor::from_slice(&[0i8; 3]).unwrap();
    narrow
        .copy_(&Tensor::from_slice(&[255i32, 256, -129]).unwrap())
        .unwrap();
    assert_eq!(narrow.to_vec::<i8>().unwrap(), [-1, 0, 127]);

    let source = Tensor::from_slice(&[
        C128::new(0.0, 2.0),
        C128::new(-0.0, 0.0),
        C128::new(f64::NAN, 0.0),
    ])
    .unwrap();
    let mut flags = Tensor::from_bool_slice(&[false; 3]).unwrap();
    flags.copy_(&source).unwrap();
    assert_eq!(flags.to_vec::<Bool>().unwrap(), [Bool(1), Bool(0), Bool(1)]);
}

#[test]
fn broadcast_vjp_casts_back_to_every_float_and_complex_source() {
    let kinds = [
        NumericKind::F32,
        NumericKind::F64,
        NumericKind::F16,
        NumericKind::Bf16,
        NumericKind::C64,
        NumericKind::C128,
    ];

    for source_kind in kinds {
        for target_kind in kinds {
            let source = Tensor::from_slice(&[1.0f64, 2.0])
                .unwrap()
                .cast(source_kind.dtype())
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let previous = Tensor::zeros_for(&[2, 2], target_kind.dtype())
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let mut target = previous.neg().unwrap();
            target.copy_(&source).unwrap();

            let seed = Tensor::from_slice(&[
                C128::new(1.0, 10.0),
                C128::new(2.0, 20.0),
                C128::new(3.0, 30.0),
                C128::new(4.0, 40.0),
            ])
            .unwrap()
            .reshape(&[2, 2])
            .unwrap()
            .cast(target_kind.dtype())
            .unwrap();
            target
                .backward_with(crate::BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let gradient = source.grad().unwrap();
            assert_eq!(gradient.dtype().identity(), source_kind.dtype().identity());
            assert_eq!(gradient.shape(), &[2]);
            let complex = source_kind.dtype().caps().complex && target_kind.dtype().caps().complex;
            assert_eq!(
                gradient
                    .cast(&crate::C128_DTYPE)
                    .unwrap()
                    .to_vec::<C128>()
                    .unwrap(),
                [
                    C128::new(4.0, if complex { 40.0 } else { 0.0 }),
                    C128::new(6.0, if complex { 60.0 } else { 0.0 }),
                ],
                "{source_kind:?} to {target_kind:?}"
            );
            assert!(previous.grad().is_none());
        }
    }
}

#[test]
fn empty_broadcast_vjp_returns_zero_to_the_source() {
    let source = Tensor::from_slice(&[1.0f64, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let mut target = Tensor::zeros_for(&[0, 2], &F64_DTYPE).unwrap();
    target.copy_(&source).unwrap();

    target
        .backward_with(crate::BackwardOptions {
            seed: Some(Tensor::zeros_for(&[0, 2], &F64_DTYPE).unwrap()),
            retain: false,
        })
        .unwrap();

    assert_eq!(source.grad().unwrap().to_vec::<f64>().unwrap(), [0.0; 2]);
}

#[test]
fn failed_shape_or_conversion_keeps_the_previous_snapshot() {
    let mut target = Tensor::from_slice(&[7i8, 8]).unwrap();
    let sibling = target.clone();
    let invalid_shape = Tensor::from_slice(&[1i8, 2, 3]).unwrap();
    assert_eq!(
        target.copy_(&invalid_shape).unwrap_err().kind(),
        ErrorKind::Shape
    );
    let invalid_value = Tensor::from_slice(&[1.0f64, f64::INFINITY]).unwrap();
    assert_eq!(
        target.copy_(&invalid_value).unwrap_err().kind(),
        ErrorKind::Execution
    );
    assert_eq!(target.to_vec::<i8>().unwrap(), [7, 8]);
    assert_eq!(sibling.to_vec::<i8>().unwrap(), [7, 8]);
}
