pub(super) mod device;
pub(super) mod policy;

use super::Tensor;
use crate::error::ErrorKind;

#[test]
fn like_fills_keep_all_seventeen_dtypes_and_make_contiguous_detached_storage() {
    use crate::{Bf16, Bool, C64, C128, F16};

    check_like_fills(Bool(0), Bool(1), Bool(1));
    check_like_fills(0i8, 1i8, 3i8);
    check_like_fills(0u8, 1u8, 3u8);
    check_like_fills(0i16, 1i16, 3i16);
    check_like_fills(0u16, 1u16, 3u16);
    check_like_fills(0i32, 1i32, 3i32);
    check_like_fills(0u32, 1u32, 3u32);
    check_like_fills(0i64, 1i64, 3i64);
    check_like_fills(0u64, 1u64, 3u64);
    check_like_fills(0i128, 1i128, 3i128);
    check_like_fills(0u128, 1u128, 3u128);
    check_like_fills(0f32, 1f32, 3f32);
    check_like_fills(0f64, 1f64, 3f64);
    check_like_fills(F16(0), F16(0x3c00), F16(0x4200));
    check_like_fills(Bf16(0), Bf16(0x3f80), Bf16(0x4040));
    check_like_fills(C64::new(0.0, 0.0), C64::new(1.0, 0.0), C64::new(3.0, 0.0));
    check_like_fills(
        C128::new(0.0, 0.0),
        C128::new(1.0, 0.0),
        C128::new(3.0, 0.0),
    );
}

fn check_like_fills<T: crate::Element + PartialEq + std::fmt::Debug>(zero: T, one: T, three: T) {
    for shape in [&[][..], &[0, 3], &[1], &[17], &[2, 3], &[1; 9]] {
        let count = shape.iter().product();
        let source = Tensor::from_iter(std::iter::repeat_n(zero, count), shape).unwrap();

        for mut output in [
            Tensor::empty_with(shape, crate::TensorOptions::new(T::descriptor())).unwrap(),
            source.empty_like().unwrap(),
        ] {
            assert!(output.value().is_uninitialized());
            assert_eq!(output.dtype(), source.dtype());
            assert_eq!(output.shape(), source.shape());
            assert_eq!(output.device(), source.device());
            assert!(output.track().is_none());
            let allocation_only = output.clone();
            output.fill_(3i32).unwrap();
            assert!(allocation_only.value().is_uninitialized());
            assert_eq!(output.to_vec::<T>().unwrap(), vec![three; count]);
            assert_eq!(allocation_only.to_vec::<T>().unwrap(), vec![zero; count]);
        }

        let transposed = (source.rank() == 2).then(|| source.transpose(0, 1).unwrap());
        let expanded =
            (source.numel() == 1 && source.rank() <= 2).then(|| source.expand(&[2, 3]).unwrap());

        for source in std::iter::once(&source)
            .chain(transposed.iter())
            .chain(expanded.iter())
        {
            for (output, expected) in [
                (source.zeros_like().unwrap(), zero),
                (source.ones_like().unwrap(), one),
                (source.full_like(3i32).unwrap(), three),
            ] {
                assert_eq!(output.shape(), source.shape());
                assert_eq!(output.dtype(), source.dtype());
                assert_eq!(output.device(), source.device());
                assert!(output.layout().is_contiguous());
                assert!(output.track().is_none());
                assert_eq!(
                    output.to_vec::<T>().unwrap(),
                    vec![expected; source.numel()]
                );
                assert_eq!(source.to_vec::<T>().unwrap(), vec![zero; source.numel()]);
            }
        }
    }
}

#[test]
fn like_fills_use_the_source_owner_without_realizing_its_graph() {
    use crate::runtime::CPU_DEVICE;
    use crate::{F32_DTYPE, Runtime};

    let source = Tensor::from_slice(&[2.0f32, 4.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let index = Tensor::from_slice(&[2i64]).unwrap();
    let pending = source.gather(0, &index).unwrap();
    assert!(!pending.value().is_ready());
    let mut builder = Runtime::builder();
    builder.register_dtype(F32_DTYPE).unwrap();
    builder.register_device(CPU_DEVICE).unwrap();

    builder.build().unwrap().enter(|| {
        let empty = pending.empty_like().unwrap();
        assert_eq!(empty.device(), pending.device());
        assert!(empty.track().is_none());
        assert!(empty.value().is_uninitialized());
        for output in [
            pending.zeros_like().unwrap(),
            pending.ones_like().unwrap(),
            pending.full_like(3i32).unwrap(),
        ] {
            assert_eq!(output.device(), pending.device());
            assert!(output.track().is_none());
            assert!(output.value().is_ready());
        }
    });

    assert!(!pending.value().is_ready());
    assert!(matches!(pending.eval(), Err(error) if error.kind() == ErrorKind::Index));
}

#[test]
fn full_like_preserves_scalar_bits_and_refuses_overflow_even_for_empty_shapes() {
    let source = Tensor::scalar(1.0f64).unwrap();
    for value in [
        -0.0,
        f64::from_bits(1),
        f64::INFINITY,
        f64::from_bits(0x7ff8_0000_0000_0042),
    ] {
        let output = source.full_like(value).unwrap().to_vec::<f64>().unwrap();
        assert_eq!(output[0].to_bits(), value.to_bits());
    }

    let source = Tensor::from_slice(&[crate::C128::new(0.0, 0.0)]).unwrap();
    let value = crate::C128::new(1.0 + 2f64.powi(-40), -3.0);
    assert_eq!(
        source
            .full_like(value)
            .unwrap()
            .to_vec::<crate::C128>()
            .unwrap(),
        [value]
    );

    for shape in [&[][..], &[0], &[17]] {
        let source =
            Tensor::from_iter(std::iter::repeat_n(0i8, shape.iter().product()), shape).unwrap();
        assert!(matches!(source.full_like(128i32), Err(error) if error.kind() == ErrorKind::Dtype));
    }
}

#[test]
fn constructor_rejects_conflicting_registered_representation() {
    use crate::dtype::DtypeSpec;
    use crate::runtime::CPU_DEVICE;
    use crate::{Dtype, F32_DTYPE, Runtime};
    let conflicting = Dtype::try_new(DtypeSpec {
        identity: F32_DTYPE.identity(),
        width: 8,
        alignment: 8,
        element_stride: 8,
        caps: F32_DTYPE.caps(),
        zero: &[0; 8],
    })
    .expect("valid descriptor with conflicting identity");

    let mut builder = Runtime::builder();
    builder.register_dtype(conflicting).expect("register dtype");
    builder
        .register_device(CPU_DEVICE)
        .expect("register device");
    builder.build().expect("runtime").enter(|| {
        for result in [
            Tensor::scalar(1.0f32),
            Tensor::zeros(&[1]),
            Tensor::ones(&[1]),
        ] {
            assert!(matches!(result, Err(error) if error.kind() == ErrorKind::Dtype));
        }
    });
}

#[test]
fn from_iter_count_mismatch_is_shape() {
    assert_shape_err(Tensor::from_iter([1.0f32, 2.0], &[3]));
    assert_shape_err(Tensor::from_iter([1.0f32, 2.0, 3.0], &[2]));
}

fn assert_shape_err(result: Result<Tensor, crate::error::TensorError>) {
    match result {
        Err(error) => assert_eq!(error.kind(), ErrorKind::Shape),
        Ok(_) => panic!("expected shape error"),
    }
}

#[test]
fn empty_zero_dim_allocates_no_buffer() {
    let tensor = Tensor::zeros(&[0, 2]).expect("empty zeros");
    assert_eq!(tensor.numel(), 0);
    assert!(tensor.layout().is_empty());
    assert_eq!(tensor.layout().address_span(), None);
    let values: Vec<f32> = tensor.to_vec().expect("empty to_vec");
    assert!(values.is_empty());
    assert!(
        tensor
            .host_read::<f32>()
            .expect("empty host_read")
            .as_slice()
            .is_empty()
    );
}

#[test]
fn scalar_roundtrip_via_to_vec() {
    let tensor = Tensor::scalar(3.5f32).expect("scalar");
    assert_eq!(tensor.rank(), 0);
    assert_eq!(tensor.shape(), &[] as &[usize]);
    assert_eq!(tensor.numel(), 1);
    assert_eq!(tensor.to_vec::<f32>().expect("roundtrip"), [3.5]);
    let read = tensor.host_read::<f32>().expect("host_read");
    drop(tensor);
    assert_eq!(read.as_slice(), &[3.5]);
}

#[test]
fn from_bool_slice_encodes_zero_one() {
    use crate::dtype::Bool;
    let tensor = Tensor::from_bool_slice(&[false, true, false]).expect("bool slice");
    assert_eq!(tensor.dtype().identity(), crate::BOOL_DTYPE.identity());
    assert_eq!(tensor.shape(), &[3]);
    let values = tensor.to_vec::<Bool>().expect("bool to_vec");
    assert_eq!(values, [Bool(0), Bool(1), Bool(0)]);
    assert_eq!(
        tensor
            .host_read::<Bool>()
            .expect("bool host_read")
            .as_slice(),
        &[Bool(0), Bool(1), Bool(0)]
    );
}

#[test]
fn bool_tensor_rejects_f32_observation() {
    let tensor = Tensor::from_bool_slice(&[true]).expect("bool");
    let error = match tensor.host_read::<f32>() {
        Err(error) => error,
        Ok(_) => panic!("expected dtype mismatch"),
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
    let error = match tensor.to_vec::<f32>() {
        Err(error) => error,
        Ok(_) => panic!("expected dtype mismatch"),
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
}

#[test]
fn options_constructors_keep_each_installed_dtype() {
    use crate::dtype::{BOOL_DTYPE, Bool, F32_DTYPE, F64_DTYPE, I64_DTYPE, TensorOptions};
    let wide = Tensor::zeros_with(&[2, 3], TensorOptions::new(&F64_DTYPE)).expect("f64 zeros");
    assert_eq!(wide.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(wide.to_vec::<f64>().expect("f64 values"), [0.0; 6]);
    let narrow = Tensor::zeros_with(&[2], TensorOptions::default()).expect("default zeros");
    assert_eq!(narrow.dtype().identity(), F32_DTYPE.identity());
    let ints = Tensor::zeros_with(&[3], TensorOptions::new(&I64_DTYPE)).expect("i64 zeros");
    assert_eq!(ints.to_vec::<i64>().expect("i64 values"), [0; 3]);
    let flags = Tensor::zeros_with(&[1], TensorOptions::new(&BOOL_DTYPE)).expect("bool zeros");
    assert_eq!(flags.to_vec::<Bool>().expect("bool values"), [Bool(0)]);
    let value = Tensor::scalar(1.0f64 + 2f64.powi(-40)).expect("f64 scalar");
    assert_eq!(value.dtype().identity(), F64_DTYPE.identity());
    assert_eq!(
        value.to_vec::<f64>().expect("f64 scalar")[0],
        1.0 + 2f64.powi(-40)
    );
    let error = value.to_vec::<f32>().expect_err("f64 is not f32");
    assert_eq!(error.kind(), ErrorKind::Dtype);
}

#[test]
fn from_iter_rejects_noncanonical_bool_byte() {
    use crate::dtype::Bool;
    let error = match Tensor::from_iter([Bool(2)], &[1]) {
        Err(error) => error,
        Ok(_) => panic!("expected byte 2 to fail"),
    };
    assert_eq!(error.kind(), ErrorKind::Dtype);
}
