//! `options.device` for `arange_with` follows `zeros_with`: `None` and the registered CPU are
//! accepted and an unregistered device is refused with the same kind at the call. Placement on
//! a registered foreign backend is in `device_submission`, which owns the fake backend.
use train_station::{
    Arange, BuiltinCpuProvider, ErrorKind, Runtime, Tensor, TensorOptions, default_runtime,
};

fn spec() -> Arange<i64> {
    Arange::new(0, 4, 1)
}

#[test]
fn none_and_the_registered_cpu_are_accepted_and_agree() {
    let runtime = default_runtime().unwrap();
    let cpu = *runtime.cpu_device().unwrap();
    let default = Tensor::arange_with(spec(), TensorOptions::default()).unwrap();
    let explicit = Tensor::arange_with(spec(), TensorOptions::default().with_device(cpu)).unwrap();

    assert_eq!(explicit.device(), &cpu);
    assert_eq!(default.device(), &cpu);
    assert_eq!(explicit.shape(), default.shape());
    assert_eq!(explicit.to_vec::<f32>().unwrap(), [0.0, 1.0, 2.0, 3.0]);

    let integers = TensorOptions::new(&train_station::I64_DTYPE).with_device(cpu);
    let integers = Tensor::arange_with(spec(), integers).unwrap();
    assert_eq!(integers.to_vec::<i64>().unwrap(), [0, 1, 2, 3]);

    // An empty range is placed like any other.
    let empty = Arange::new(4i64, 0, 1);
    let empty = Tensor::arange_with(empty, TensorOptions::default().with_device(cpu)).unwrap();
    assert_eq!(empty.device(), &cpu);
    assert_eq!(empty.shape(), [0]);
}

#[test]
fn an_unregistered_device_is_refused_at_the_call_like_zeros_with() {
    let other = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let foreign = *other.cpu_device().unwrap();
    let options = TensorOptions::default().with_device(foreign);
    let zeros = Tensor::zeros_with(&[4], options).map(|_| ()).unwrap_err();
    assert_eq!(zeros.kind(), ErrorKind::Device);

    let arange = Tensor::arange_with(spec(), options)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(arange.kind(), zeros.kind());

    // Refused before any value validation: the placement kind also wins for an empty range.
    let empty = Arange::new(4i64, 0, 1);
    let refused = Tensor::arange_with(empty, options).map(|_| ()).unwrap_err();
    assert_eq!(refused.kind(), ErrorKind::Device);

    // The refusal leaves the default runtime usable.
    let value = Tensor::arange(spec()).unwrap();
    assert_eq!(value.to_vec::<i64>().unwrap(), [0, 1, 2, 3]);
}

#[test]
fn values_and_dtypes_are_refused_before_the_device_is_consulted() {
    let other = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let options = TensorOptions::default().with_device(*other.cpu_device().unwrap());

    let zero_step = Arange::new(0i64, 4, 0);
    let refused = Tensor::arange_with(zero_step, options);
    assert_eq!(refused.err().unwrap().kind(), ErrorKind::Shape);

    let bool_output =
        TensorOptions::new(&train_station::BOOL_DTYPE).with_device(*other.cpu_device().unwrap());
    let refused = Tensor::arange_with(spec(), bool_output);
    assert_eq!(refused.err().unwrap().kind(), ErrorKind::Dtype);
}
