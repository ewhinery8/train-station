//! `options.device` and the default device on the host-only runtimes: `None` and the
//! registered CPU place alike for every entry point, a device of another runtime is refused
//! at the call with the Device kind (also for empty shapes) and a constructor reads the
//! runtime in scope at the call.
use train_station::{
    BuiltinCpuProvider, ErrorKind, F32_DTYPE, F64_DTYPE, Runtime, Tensor, TensorOptions,
    default_runtime,
};

use super::{BUILT_IN_DTYPES, shapes};

#[test]
fn none_and_the_registered_cpu_place_alike_for_every_entry_point() {
    let runtime = default_runtime().unwrap();
    let cpu = *runtime.cpu_device().unwrap();

    for shape in shapes() {
        for dtype in BUILT_IN_DTYPES {
            let implicit = Tensor::zeros_with(&shape, TensorOptions::new(dtype)).unwrap();
            let explicit =
                Tensor::zeros_with(&shape, TensorOptions::new(dtype).with_device(cpu)).unwrap();
            assert_eq!(implicit.device(), &cpu);
            assert_eq!(explicit.device(), &cpu);
            assert_eq!(explicit.shape(), implicit.shape());
            assert_eq!(explicit.dtype().identity(), implicit.dtype().identity());
        }

        for tensor in [
            Tensor::zeros(&shape).unwrap(),
            Tensor::ones(&shape).unwrap(),
            Tensor::full(&shape, 3.0).unwrap(),
        ] {
            assert_eq!(tensor.device(), &cpu);
        }
    }

    for tensor in [
        Tensor::scalar(1u8).unwrap(),
        Tensor::from_slice(&[1.5f64]).unwrap(),
        Tensor::from_bool_slice(&[true]).unwrap(),
        Tensor::from_iter([1i32, 2], &[2]).unwrap(),
    ] {
        assert_eq!(tensor.device(), &cpu);
    }
}

#[test]
fn a_device_of_another_runtime_is_refused_at_the_call_for_every_shape_and_dtype() {
    let other = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let foreign = *other.cpu_device().unwrap();

    for shape in shapes() {
        for dtype in BUILT_IN_DTYPES {
            let options = TensorOptions::new(dtype).with_device(foreign);
            let error = Tensor::zeros_with(&shape, options).map(|_| ()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Device, "{shape:?}");
        }
    }

    // Shape and layout refusals are judged first, then the device.
    let options = TensorOptions::default().with_device(foreign);
    let error = Tensor::zeros_with(&[usize::MAX], options)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Layout);
}

#[test]
fn a_constructor_reads_the_runtime_in_scope_at_the_call() {
    let narrow = {
        let mut builder = Runtime::builder();
        builder.register_dtype(F32_DTYPE).unwrap();
        builder
            .register_device(train_station::runtime::CPU_DEVICE)
            .unwrap();
        builder.build().unwrap()
    };
    let default = default_runtime().unwrap();
    narrow.enter(|| {
        assert!(Tensor::scalar(1.0f32).is_ok());
        let error = Tensor::scalar(1.0f64).map(|_| ()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        let wide = TensorOptions::new(&F64_DTYPE);
        let error = Tensor::zeros_with(&[2], wide).map(|_| ()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Dtype);
        let cpu = *narrow.cpu_device().unwrap();
        assert_eq!(Tensor::zeros(&[2]).unwrap().device(), &cpu);
        assert_ne!(&cpu, default.cpu_device().unwrap());
    });

    assert!(Tensor::scalar(1.0f64).is_ok());
}
