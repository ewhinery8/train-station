#![cfg(feature = "io")]

//! Bit-exact public construction/codec bridge and logical-layout oracle.
use std::iter::FusedIterator;

use train_station::io::{
    Bf16Codec, BoolCodec, C64Codec, C128Codec, F16Codec, F32Codec, F64Codec, I8Codec, I16Codec,
    I32Codec, I64Codec, I128Codec, U8Codec, U16Codec, U32Codec, U64Codec, U128Codec,
};
use train_station::io::{Codec, CodecRegistry, Limits, LoadContext};
use train_station::{
    Bf16, Bool, C64, C128, Element, F16, SliceRange, Tensor, TensorBuilder, default_runtime,
};

#[allow(clippy::chunks_exact_to_as_chunks)] // Associated const width is not a stable generic const expression.
fn roundtrip<C: Codec>(values: &[C::Element], expected: &[u8]) {
    let runtime = default_runtime().unwrap();
    let mut builder = TensorBuilder::<C::Element>::try_new(&runtime, &[values.len()]).unwrap();
    for chunk in values.chunks(2) {
        builder.extend(chunk).unwrap();
    }
    let tensor = builder.finish().unwrap();

    let registration = CodecRegistry::builtins()
        .for_dtype(C::Element::descriptor().identity())
        .unwrap();

    let mut wire = Vec::new();
    let work = registration
        .encode(&tensor, (&mut wire, Limits::default()))
        .unwrap();

    assert_eq!(wire, expected);
    assert_eq!(work.wire_bytes, expected.len());
    assert_eq!(work.native_bytes, std::mem::size_of_val(values));
    if cfg!(target_endian = "little") {
        assert_eq!(work.peak_staging_bytes, 0);
    }

    let context = LoadContext::new(&runtime);
    let mut session = context.session(Limits::default());
    let (loaded, work) = session
        .load(
            (registration, &[values.len()]),
            (&mut wire.as_slice(), wire.len()),
        )
        .unwrap();

    assert!(loaded.grad().is_none());
    assert!(loaded.transfer().is_ok());
    assert_eq!(session.selected_bytes(), std::mem::size_of_val(values));
    assert!(work.peak_staging_bytes <= Limits::default().spec().chunk_bytes);

    let mut checked = Vec::new();
    registration
        .encode(&loaded, (&mut checked, Limits::default()))
        .unwrap();
    assert_eq!(checked, expected);

    // The independently specified wire bytes also certify the public scalar codec.
    for (value, bytes) in values
        .iter()
        .copied()
        .zip(expected.chunks_exact(C::ID.wire_width))
    {
        let mut encoded = vec![0; C::ID.wire_width];
        C::encode(value, &mut encoded).unwrap();
        assert_eq!(encoded, bytes);
        C::encode(C::decode(bytes).unwrap(), &mut encoded).unwrap();
        assert_eq!(encoded, bytes);
    }
}

#[test]
fn all_seventeen_builtins_preserve_exact_wire_bits() {
    roundtrip::<BoolCodec>(&[Bool(0), Bool(1)], &[0, 1]);
    roundtrip::<I8Codec>(&[i8::MIN, -1, i8::MAX], &[0x80, 0xff, 0x7f]);
    roundtrip::<U8Codec>(&[0, 255], &[0, 255]);
    macro_rules! integer {
        ($codec:ty,$element:ty,$width:expr) => {{
            let mut bytes = vec![0; $width * 3];
            bytes[$width - 1] = 0x80;
            bytes[$width..2 * $width].fill(255);
            bytes[2 * $width..].fill(255);
            bytes[3 * $width - 1] = 0x7f;
            roundtrip::<$codec>(&[<$element>::MIN, -1, <$element>::MAX], &bytes);
        }};
    }
    integer!(I16Codec, i16, 2);
    integer!(I32Codec, i32, 4);
    integer!(I64Codec, i64, 8);
    integer!(I128Codec, i128, 16);
    macro_rules! unsigned {
        ($codec:ty,$element:ty,$width:expr) => {{
            let mut bytes = vec![0; $width * 2];
            bytes[$width..].fill(255);
            roundtrip::<$codec>(&[0, <$element>::MAX], &bytes);
        }};
    }
    unsigned!(U16Codec, u16, 2);
    unsigned!(U32Codec, u32, 4);
    unsigned!(U64Codec, u64, 8);
    unsigned!(U128Codec, u128, 16);
    roundtrip::<F32Codec>(
        &[0.0, -0.0, f32::from_bits(0x7fc12345), f32::NEG_INFINITY],
        &[
            0, 0, 0, 0, 0, 0, 0, 128, 0x45, 0x23, 0xc1, 0x7f, 0, 0, 128, 255,
        ],
    );
    roundtrip::<F32Codec>(
        &[f32::from_bits(1), f32::from_bits(0x7f812345)],
        &[1, 0, 0, 0, 0x45, 0x23, 0x81, 0x7f],
    );
    roundtrip::<F64Codec>(
        &[f64::from_bits(1), f64::from_bits(0x7ff0000000000001)],
        &[1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0xf0, 0x7f],
    );
    roundtrip::<F16Codec>(
        &[F16::from_bits(1), F16::from_bits(0x7c01)],
        &[1, 0, 1, 0x7c],
    );
    roundtrip::<Bf16Codec>(
        &[Bf16::from_bits(1), Bf16::from_bits(0x7f81)],
        &[1, 0, 0x81, 0x7f],
    );
    roundtrip::<F64Codec>(
        &[-0.0, f64::from_bits(0xfff8123456789abc)],
        &[
            0, 0, 0, 0, 0, 0, 0, 128, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12, 0xf8, 0xff,
        ],
    );
    roundtrip::<F16Codec>(
        &[F16::from_bits(0x8000), F16::from_bits(0x7e55)],
        &[0, 128, 0x55, 0x7e],
    );
    roundtrip::<Bf16Codec>(
        &[Bf16::from_bits(0x8000), Bf16::from_bits(0xffc5)],
        &[0, 128, 0xc5, 0xff],
    );
    roundtrip::<C64Codec>(
        &[C64::new(-0.0, f32::from_bits(0x7fc12345))],
        &[0, 0, 0, 128, 0x45, 0x23, 0xc1, 0x7f],
    );
    roundtrip::<C128Codec>(
        &[C128::new(-0.0, f64::from_bits(0xfff8123456789abc))],
        &[
            0, 0, 0, 0, 0, 0, 0, 128, 0xbc, 0x9a, 0x78, 0x56, 0x34, 0x12, 0xf8, 0xff,
        ],
    );
}

fn logical(tensor: &Tensor, expected: &[i32]) {
    fn contracts(iterator: impl ExactSizeIterator<Item = i32> + FusedIterator, expected: &[i32]) {
        let mut iterator = iterator;
        assert_eq!(iterator.len(), expected.len());
        for &value in expected {
            assert_eq!(iterator.next(), Some(value));
        }
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.len(), 0);
    }

    contracts(tensor.logical_elements::<i32>().unwrap(), expected);

    let registration = CodecRegistry::builtins()
        .for_dtype(i32::descriptor().identity())
        .unwrap();

    let mut wire = vec![];
    registration
        .encode(tensor, (&mut wire, Limits::default()))
        .unwrap();

    let expected: Vec<u8> = expected
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();

    assert_eq!(wire, expected);
}

#[test]
fn logical_scalar_empty_transpose_offset_negative_broadcast_and_high_rank() {
    let base = Tensor::from_iter(0i32..12, &[3, 4]).unwrap();
    logical(&base, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    logical(
        &base.transpose(0, 1).unwrap(),
        &[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11],
    );
    logical(
        &base.slice(0, SliceRange::new(1, 3)).unwrap(),
        &[4, 5, 6, 7, 8, 9, 10, 11],
    );
    logical(
        &base
            .index(&[
                train_station::IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: 1,
                },
                train_station::IndexSpec::Slice {
                    start: None,
                    end: None,
                    step: -1,
                },
            ])
            .unwrap(),
        &[3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8],
    );
    logical(&Tensor::scalar(7i32).unwrap(), &[7]);
    logical(
        &Tensor::scalar(7i32).unwrap().expand(&[2, 3]).unwrap(),
        &[7; 6],
    );
    logical(
        &Tensor::from_iter(std::iter::empty::<i32>(), &[0, 3]).unwrap(),
        &[],
    );
    logical(
        &base
            .reshape(&[1, 1, 1, 1, 1, 1, 1, 1, 3, 4])
            .unwrap()
            .transpose(8, 9)
            .unwrap(),
        &[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11],
    );
    assert!(base.logical_elements::<f32>().is_err());
}

#[test]
fn builder_errors_leave_prefix_unpublished_and_iterator_pins_old_generation() {
    let runtime = default_runtime().unwrap();
    let mut builder = TensorBuilder::<Bool>::try_new(&runtime, &[3]).unwrap();
    builder.extend(&[Bool(1)]).unwrap();
    assert!(builder.extend(&[Bool(0), Bool(2)]).is_err());
    assert!(builder.extend(&[Bool(0); 3]).is_err());
    builder.extend(&[Bool(0), Bool(1)]).unwrap();

    assert_eq!(
        builder.finish().unwrap().to_vec::<Bool>().unwrap(),
        vec![Bool(1), Bool(0), Bool(1)]
    );
    assert!(TensorBuilder::<f32>::try_new(&runtime, &[usize::MAX, 2]).is_err());
    assert!(
        TensorBuilder::<f32>::try_new(&runtime, &[1])
            .unwrap()
            .finish()
            .is_err()
    );

    let empty = TensorBuilder::<i32>::try_new(&runtime, &[0])
        .unwrap()
        .finish()
        .unwrap();
    logical(&empty, &[]);

    let source = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    let mut alias = source.clone();
    let mut iterator = source.logical_elements::<f32>().unwrap();
    alias.add_(&Tensor::scalar(5.0f32).unwrap()).unwrap();

    assert_eq!(iterator.next(), Some(1.0));
    assert_eq!(iterator.collect::<Vec<_>>(), vec![2.0, 3.0]);
}

#[test]
fn wire_oracle_rejects_a_planted_value_fault_and_loaded_state_is_independent() {
    assert!(std::panic::catch_unwind(|| roundtrip::<F32Codec>(&[1.0], &[0, 0, 0, 0])).is_err());

    let owner = default_runtime().unwrap();
    let source = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let entry = CodecRegistry::builtins()
        .for_dtype(f32::descriptor().identity())
        .unwrap();
    let mut wire = vec![];
    entry
        .encode(&source, (&mut wire, Limits::default()))
        .unwrap();

    let context = LoadContext::new(&owner);
    let mut session = context.session(Limits::default());
    let (loaded, _) = session
        .load((entry, &[2]), (&mut wire.as_slice(), 8))
        .unwrap();
    let (mut independent, _) = session
        .load((entry, &[2]), (&mut wire.as_slice(), 8))
        .unwrap();

    assert!(loaded.transfer().is_ok(), "loaded Tensor is untracked");
    independent.add_(&Tensor::scalar(10.0f32).unwrap()).unwrap();
    assert_eq!(loaded.to_vec::<f32>().unwrap(), [1.0, 2.0]);
    assert_eq!(source.to_vec::<f32>().unwrap(), [1.0, 2.0]);

    let leaf = loaded.requires_grad(true).unwrap();
    leaf.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [2.0, 4.0]);
}
