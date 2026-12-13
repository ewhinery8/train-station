pub(super) mod preparation;

use std::rc::Rc;

use crate::runtime::{CpuExecutionOptions, CpuFeatures, CpuThreading};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

fn runtime(features: CpuFeatures, caller: bool) -> Runtime {
    let options = CpuExecutionOptions::new().with_max_workers(2);
    let options = if caller {
        options.with_threading(CpuThreading::CallerOnly)
    } else {
        options
    };
    let executor =
        std::sync::Arc::new(crate::runtime::CpuExecutor::try_new(options.clone()).unwrap());

    Runtime::builder()
        .cpu_features(features)
        .cpu_execution(options)
        .cpu_executor(executor)
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn plan_rebind_survives_original_graph_and_preserves_seeded_gradients() {
    let runtime = runtime(CpuFeatures::detect(), true);
    runtime.enter(|| {
        let source = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
        let output = source.square().unwrap();
        let weak_source = Rc::downgrade(source.value());
        let weak_output = Rc::downgrade(output.value());
        let artifact = output.executable().unwrap();
        assert_eq!(
            artifact.plan().numerics(),
            crate::operation::Numerics::STRICT
        );

        drop(output);
        drop(source);
        assert!(weak_source.upgrade().is_none() && weak_output.upgrade().is_none());

        for values in [[-2.0f32, 0.5, 4.0], [3.0, -1.0, 2.0]] {
            let input = Tensor::from_slice(&values)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let outputs = artifact.run(&runtime, &[&input]).unwrap();
            assert_eq!(outputs[0].to_vec::<f32>().unwrap(), values.map(|x| x * x));

            let seed = Tensor::from_slice(&[0.5f32, -2.0, 3.0]).unwrap();
            outputs[0]
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let expected: Vec<_> = values
                .iter()
                .zip([0.5f32, -2.0, 3.0])
                .map(|(value, seed)| (2.0 * value) * seed)
                .collect();
            assert_eq!(input.grad().unwrap().to_vec::<f32>().unwrap(), expected);
        }

        assert_eq!(runtime.cpu_executor().started_worker_count(), 0);
    });
}

#[test]
fn plan_direct_masks_empty_tails_and_strides_have_identical_paths_and_bits() {
    for features in [CpuFeatures::NONE, CpuFeatures::detect()] {
        let runtime = runtime(features, true);
        runtime.enter(|| {
            for n in [0, 1, 7, 8, 9, 17, 65537] {
                let left = Tensor::from_iter((0..n).map(|i| i as f32 * 0.25), &[n]).unwrap();
                let right = Tensor::from_iter((0..n).map(|i| -(i as f32) * 0.5), &[n]).unwrap();
                let direct = left.add(&right).unwrap();
                let executable = direct.executable().unwrap();

                runtime.clear_selected_paths();
                let expected = direct.to_vec::<f32>().unwrap();
                let paths = runtime.selected_paths();

                runtime.clear_selected_paths();
                let planned = executable.run(&runtime, &[&left, &right]).unwrap();

                assert_eq!(planned[0].to_vec::<f32>().unwrap(), expected);
                assert_eq!(runtime.selected_paths(), paths);
                assert_eq!(
                    expected,
                    (0..n).map(|i| -(i as f32) * 0.25).collect::<Vec<_>>()
                );
            }

            let source = Tensor::from_iter((0..35).map(|i| i as f32), &[5, 7]).unwrap();
            let input = source.transpose(0, 1).unwrap();
            let direct = input.add(&input).unwrap();
            let executable = direct.executable().unwrap();
            let expected = direct.to_vec::<f32>().unwrap();

            assert_eq!(
                executable.run(&runtime, &[&input, &input]).unwrap()[0]
                    .to_vec::<f32>()
                    .unwrap(),
                expected
            );
            assert!(executable.run(&runtime, &[&source, &source]).is_err());
        });
    }
}

#[test]
fn plan_rebinds_actual_smaller_grant_and_retains_immutable_preference() {
    let runtime = runtime(CpuFeatures::detect(), false);
    runtime.enter(|| {
        let input = Tensor::from_iter(std::iter::repeat_n(2.0f32, 262145), &[262145]).unwrap();
        let direct = input.add(&input).unwrap();
        let artifact = direct.executable().unwrap();
        let preferred = artifact.plan().configuration();
        #[cfg(feature = "parallel")]
        assert_eq!(preferred.workers(), 2);

        runtime.cpu_executor().set_capacity(1).unwrap();
        runtime.clear_selected_paths();
        let planned = artifact.run(&runtime, &[&input, &input]).unwrap();

        assert!(
            planned[0]
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|&x| x == 4.0)
        );

        let paths = runtime.selected_paths();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].workers(), 1);
        assert_eq!(artifact.plan().configuration(), preferred);

        assert_eq!(
            direct.to_vec::<f32>().unwrap(),
            planned[0].to_vec::<f32>().unwrap()
        );
    });
}

#[test]
fn plan_declines_views_consumed_recipes_and_discovered_shapes_without_poisoning() {
    let runtime = runtime(CpuFeatures::detect(), true);
    runtime.enter(|| {
        let input = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();

        assert!(input.executable().is_err());
        assert!(input.reshape(&[3, 1]).unwrap().executable().is_err());

        let output = input.square().unwrap();
        output.eval().unwrap();
        assert!(output.executable().is_err());

        let mask = Tensor::from_bool_slice(&[true, false, true]).unwrap();
        let selected = input.masked_select(&mask).unwrap();
        assert!(selected.executable().is_err());
        assert_eq!(selected.to_vec::<f32>().unwrap(), [1.0, 3.0]);
    });
}

#[test]
fn plan_forced_schedule_and_special_bits_execute_exactly() {
    let runtime = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            ("add_cpu_scalar", "1.0.0"),
            ("serial-scalar-cleanup", 1),
        ))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let values = [
            -0.0f32,
            0.0,
            f32::from_bits(1),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::from_bits(0xffc01234),
            1.0,
        ];

        let input = Tensor::from_slice(&values).unwrap();
        let direct = input.add(&input).unwrap();
        let artifact = direct.executable().unwrap();

        assert!(runtime.selected_paths().is_empty());

        let expected: Vec<_> = direct
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let direct_path = runtime.selected_paths();

        runtime.clear_selected_paths();
        let planned = artifact.run(&runtime, &[&input, &input]).unwrap();

        assert_eq!(
            planned[0]
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(runtime.selected_paths(), direct_path);
        assert_eq!(
            direct_path[0].configuration().name(),
            "serial-scalar-cleanup"
        );
    });
}
