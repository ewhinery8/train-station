use crate::Tensor;
use crate::execution::Value;
use crate::tensor::Layout;

#[test]
#[cfg(feature = "parallel")]
fn packed_copy_teams_preserve_offset_bits_and_odd_tail() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_FOCUSED_COPY_TEAMS",
        "ops::shared::tests::copy_scalar::packed_copy_teams_preserve_offset_bits_and_odd_tail",
    ) {
        return;
    }

    use crate::kernel::DispatchMode;
    use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, HardwareProfile, Runtime};

    let hardware = HardwareProfile::detect();
    let cores = hardware
        .physical_core_count()
        .unwrap_or(hardware.logical_processor_count());
    if cores < 24 {
        return;
    }

    let n = (1 << 20) + 17;
    let encodings = [0u32, 0x8000_0000, 0x7fc0_0123, 0x7f80_0000, 1, 0x3f80_0000];
    let values: Vec<_> = (0..n + 1)
        .map(|index| f32::from_bits(encodings[index % encodings.len()]))
        .collect();

    for (name, workers) in [
        ("team2-scalar-cleanup", 2),
        ("team4-scalar-cleanup", 4),
        ("copy-team8", 8),
        ("copy-team16", 16),
        ("copy-team24", 24),
    ] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(24))
            .dispatch_trace_limit(4)
            .dispatch_mode(DispatchMode::force_schedule(
                ("copy_f32_cpu", "1.0.0"),
                (name, workers),
            ))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let storage = Tensor::from_slice(&values).unwrap();
            let source = Tensor::from_value(Value::alias_layout(
                storage.value(),
                Layout::with_offset_strides(&[n], 4, &[4], 4).unwrap(),
            ));
            let mut destination = Tensor::from_iter(std::iter::repeat_n(0.0f32, n), &[n]).unwrap();
            destination.copy_(&source).unwrap();
            let result = destination.to_vec::<f32>().unwrap();

            assert!(
                result
                    .iter()
                    .zip(&values[1..])
                    .all(|(got, wanted)| got.to_bits() == wanted.to_bits())
            );
        });

        assert_eq!(runtime.selected_paths()[0].workers(), workers);

        runtime.enter(|| {
            let storage = Tensor::from_slice(&values).unwrap();
            let source = Tensor::from_value(Value::alias_layout(
                storage.value(),
                Layout::with_offset_strides(&[n], 1, &[4], 4).unwrap(),
            ));
            let mut destination = Tensor::from_iter(std::iter::repeat_n(0.0f32, n), &[n]).unwrap();
            destination.copy_(&source).unwrap();
            let bytes: Vec<_> = values
                .iter()
                .flat_map(|value| value.to_ne_bytes())
                .collect();

            for (index, value) in destination.to_vec::<f32>().unwrap().iter().enumerate() {
                let expected =
                    u32::from_ne_bytes(bytes[1 + index * 4..5 + index * 4].try_into().unwrap());
                assert_eq!(value.to_bits(), expected);
            }
        });
    }
    for budget in [8, 12, 15] {
        let runtime = Runtime::builder()
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(budget))
            .dispatch_trace_limit(4)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let source = Tensor::from_slice(&values[..n]).unwrap();
            let mut destination = Tensor::from_iter(std::iter::repeat_n(0.0f32, n), &[n]).unwrap();
            destination.copy_(&source).unwrap();

            assert!(
                destination
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .zip(&values)
                    .all(|(got, wanted)| got.to_bits() == wanted.to_bits())
            );
        });

        assert_eq!(runtime.selected_paths()[0].workers(), 8);
    }
}

#[test]
fn scalar_ops_read_reversed_heap_rank_views() {
    let storage = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.]).unwrap();
    let shape = [1, 1, 1, 1, 1, 1, 1, 2, 3];
    let layout =
        Layout::with_offset_strides(&shape, 20, &[0, 0, 0, 0, 0, 0, 0, -12, -4], 4).unwrap();
    let reversed = Tensor::from_value(Value::alias_layout(storage.value(), layout));
    let scalar = Tensor::scalar(-2f32).unwrap();

    assert_eq!(
        reversed.mul(&scalar).unwrap().to_vec::<f32>().unwrap(),
        [-12., -10., -8., -6., -4., -2.]
    );
    assert_eq!(
        reversed.add(&scalar).unwrap().to_vec::<f32>().unwrap(),
        [4., 3., 2., 1., 0., -1.]
    );
    assert_eq!(
        reversed.square().unwrap().to_vec::<f32>().unwrap(),
        [36., 25., 16., 9., 4., 1.]
    );
    assert_eq!(reversed.sum().unwrap().to_vec::<f32>().unwrap(), [21.]);
}

#[test]
fn scalar_ops_preserve_special_values() {
    let input = Tensor::from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]).unwrap();
    let square = input.square().unwrap().to_vec::<f32>().unwrap();

    assert!(square[0].is_nan());
    assert_eq!(square[1..3], [f32::INFINITY; 2]);
    assert_eq!(square[3].to_bits(), 0f32.to_bits());
    assert!(input.sum().unwrap().to_vec::<f32>().unwrap()[0].is_nan());

    let product = input
        .mul(&Tensor::scalar(1f32).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert!(product[0].is_nan());
    assert_eq!(product[1..3], [f32::INFINITY, f32::NEG_INFINITY]);
    assert_eq!(product[3].to_bits(), (-0f32).to_bits());
}

#[test]
fn rank_two_strides_offsets_tails_and_zero_divisors_use_logical_order() {
    for columns in 1..=9 {
        let shape = [3, columns];
        let values: Vec<_> = (0..3 * columns + 1)
            .map(|index| index as f32 + 1.0)
            .collect();
        let storage = Tensor::from_slice(&values).unwrap();
        for strides in [[4, 12], [-4, -12]] {
            let offset = if strides[0] > 0 { 4 } else { 3 * columns * 4 };
            let layout = Layout::with_offset_strides(&shape, offset, &strides, 4).unwrap();
            let left = Tensor::from_value(Value::alias_layout(storage.value(), layout));
            let flat = left.to_vec::<f32>().unwrap();
            let right = Tensor::from_iter(flat.iter().map(|value| value + 0.5), &shape).unwrap();
            let expected: Vec<_> = flat.iter().map(|value| value + value + 0.5).collect();

            assert_eq!(left.add(&right).unwrap().to_vec::<f32>().unwrap(), expected);

            let row = Tensor::ones(&[1, columns]).unwrap();
            assert_eq!(
                left.add(&row).unwrap().to_vec::<f32>().unwrap(),
                flat.iter().map(|value| value + 1.0).collect::<Vec<_>>()
            );

            let mut divisors = vec![1.0f32; 3 * columns];
            divisors[3 * columns - 1] = 0.0;
            let right = Tensor::from_iter(divisors, &shape).unwrap();

            // A zero divisor is no error (IEEE): the quotient is
            // `inf` at its logical position, wherever the strided dividend stores it.
            let quotient = left.div(&right).unwrap().to_vec::<f32>().unwrap();
            let mut expected = flat.clone();
            expected[3 * columns - 1] = f32::INFINITY;

            assert_eq!(quotient, expected);
        }
    }
}
