use train_station::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn queued_device_copies_preserve_values_with_and_without_serial_waits() {
    let runtime = super::builder(Runtime::builder().install(BuiltinCpuProvider).unwrap())
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let values = [1.0f32, -2.5, 0.0, 7.0];
        let input = Tensor::from_slice(&values).unwrap();
        for serial in [false, true] {
            let output = super::apply(&input, serial).unwrap();
            assert_eq!(output.to_vec::<f32>().unwrap(), values);
            assert_eq!(output.device(), input.device());
        }
    });
}
