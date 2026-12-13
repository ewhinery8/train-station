//! Parallel physical Square row bounds and caller-only rebinding.

use crate::F32_DTYPE;
use crate::operation::TensorSpec;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;

#[test]
fn physical_square_row_teams_preserve_padding_signed_maps_and_tail_bits() {
    use crate::kernel::DispatchMode;
    use crate::plan::Plan;
    use crate::runtime::CpuExecutionOptions;
    use crate::{BuiltinCpuProvider, Runtime};

    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_mode(DispatchMode::force_schedule(
            ("square_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    for (rows, columns) in [(513usize, 33usize), (129, 129), (1, 16641)] {
        let packed = TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(&[rows, columns], 4).unwrap(),
            CPU_DEVICE,
        );
        // SAFETY: Square attributes have no value-dependent discovery.
        let mut plan =
            unsafe { Plan::operation_for(&runtime, crate::ops::Square, &[packed]) }.unwrap();
        assert_eq!(plan.configuration.workers(), 2);

        let pitch = columns.div_ceil(16) * 16;
        let physical = TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::with_offset_strides(&[rows, columns], 0, &[(pitch * 4) as isize, 4], 4)
                .unwrap(),
            CPU_DEVICE,
        );
        plan.outputs[0] = physical;

        let source: Vec<f32> = (0..1 + rows * columns)
            .map(|index| match index % 19 {
                0 => -0.0,
                1 => f32::INFINITY,
                2 => f32::from_bits(1),
                3 => f32::from_bits(0x7fc0_0123),
                _ => (index % 13) as f32 * 0.125 - 0.5,
            })
            .collect();

        check_square_row_padding(&runtime, plan, &source);
    }
}

fn check_square_row_padding(runtime: &crate::Runtime, mut plan: crate::plan::Plan, source: &[f32]) {
    use crate::kernel::{KernelInput, KernelOutput};
    use crate::plan::layout::{Preparation, Representation, Walk};

    let (rows, columns) = (plan.outputs[0].shape()[0], plan.outputs[0].shape()[1]);
    let pitch = columns.div_ceil(16) * 16;
    let representation = Representation {
        spec: plan.outputs[0].clone(),
        bytes: rows * pitch * 4,
        producer: Some(0),
        first: 1,
        last: 2,
        preparation: Preparation::Producer,
        alternatives: [0, 0, 0],
    };

    for row_step in [-(columns as isize * 4), 0, columns as isize * 4] {
        let offset = if row_step < 0 {
            4 + (rows - 1) * columns * 4
        } else {
            4
        };
        plan.inputs[0].layout =
            Layout::with_offset_strides(&[rows, columns], offset, &[row_step, 4], 4).unwrap();
        let walk = Walk::new(&plan.inputs, &plan.outputs[0]);
        let mut output = vec![0xabab_ababu32; rows * pitch + 16];
        // SAFETY: initialized source covers the signed/zero-stride map;
        // exclusive aligned output covers the padded layout and guard band.
        let inputs = unsafe {
            [KernelInput::new(
                plan.inputs[0].as_borrowed(),
                source.as_ptr().cast(),
                source.len() * 4,
            )]
        };
        // SAFETY: the output stays exclusively borrowed until all ranks join.
        let mut target = unsafe {
            KernelOutput::new(
                plan.outputs[0].as_borrowed(),
                output.as_mut_ptr().cast(),
                output.len() * 4,
            )
        };

        runtime.clear_selected_paths();
        crate::execution::physical::tiles::run_tiles(
            runtime,
            (&plan, &walk),
            (&inputs, &mut target),
        )
        .unwrap();

        let paths = runtime.selected_paths();
        let expected = runtime
            .cpu_executor()
            .client_worker_limit(runtime.cpu_client())
            .min(rows)
            .min(2);
        assert_eq!(paths[0].workers() as usize, expected, "{paths:?}");

        for row in 0..rows {
            let start = offset.wrapping_add_signed(row as isize * row_step) / 4;
            for column in 0..columns {
                let value = source[start + column];
                assert_eq!(output[row * pitch + column], (value * value).to_bits());
            }
            assert!(
                output[row * pitch + columns..(row + 1) * pitch]
                    .iter()
                    .all(|&bits| bits == 0xabab_abab)
            );
        }

        // SAFETY: every numeric job joined; only exclusive pitch gaps are filled.
        unsafe { super::super::padding(output.as_mut_ptr().cast(), &representation) };

        for row in 0..rows {
            assert!(
                output[row * pitch + columns..(row + 1) * pitch]
                    .iter()
                    .all(|&bits| bits == 0)
            );
        }

        assert!(
            output[rows * pitch..]
                .iter()
                .all(|&bits| bits == 0xabab_abab)
        );
    }
}

#[test]
fn physical_square_rows_rebind_caller_only_without_starting_helpers() {
    let options = crate::runtime::CpuExecutionOptions::new().with_max_workers(4);
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::try_new(options.clone()).unwrap());
    let runtime = crate::Runtime::builder()
        .cpu_execution(options)
        .cpu_executor(executor)
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            ("square_cpu_scalar", "1.0.0"),
            ("team2-scalar-cleanup", 2),
        ))
        .dispatch_trace_limit(8)
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let input = TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(&[513, 33], 4).unwrap(),
        CPU_DEVICE,
    );

    // SAFETY: Square attributes have no value-dependent discovery.
    let mut plan =
        unsafe { crate::plan::Plan::operation_for(&runtime, crate::ops::Square, &[input]) }
            .unwrap();
    assert_eq!(plan.configuration.workers(), 2);
    plan.outputs[0].layout = Layout::with_offset_strides(&[513, 33], 0, &[192, 4], 4).unwrap();

    runtime
        .reconfigure_cpu_execution(
            &crate::runtime::CpuExecutionOptions::new()
                .with_max_workers(4)
                .with_threading(crate::runtime::CpuThreading::CallerOnly),
        )
        .unwrap();

    check_square_row_padding(&runtime, plan, &vec![0.5; 1 + 513 * 33]);
    assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
}
