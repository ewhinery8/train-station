//! Retained automatic replacements preserve deferred original source AD.
use train_station::{BackwardOptions, ErrorKind, Tensor, no_grad};

use super::{
    Add, CPU_DEVICE, Dimension, F32_DTYPE, FusionBuilder, FusionLimits, Mul, bits, definition,
    runtime,
};

#[test]
fn automatic_retained_lowering_keeps_source_ad_and_stale_replay() {
    let runtime = runtime();
    runtime.enter(|| {
        let inputs: Vec<_> = [2.0f32, 3.0, 4.0]
            .into_iter()
            .map(|value| Tensor::from_slice(&vec![value; 1025]).unwrap())
            .collect();

        let source = inputs[0].add(&inputs[1]).unwrap().mul(&inputs[2]).unwrap();
        let artifact = source.executable().unwrap();
        assert_eq!(artifact.plan().kernel().name, "example_add_mul_packed");
        assert_eq!(artifact.plan().operation_count(), 2);
        assert_eq!(artifact.plan().fusion().unwrap().nodes().len(), 2);
        assert!(artifact.plan().tiled_configurations().is_empty());

        runtime.clear_selected_paths();
        let references: Vec<_> = inputs.iter().collect();
        assert_eq!(
            artifact.run(&runtime, &references).unwrap()[0]
                .to_vec::<f32>()
                .unwrap(),
            vec![20.0; 1025]
        );
        assert_eq!(runtime.selected_paths().len(), 1);
        assert_eq!(runtime.selected_paths()[0].name, "example_add_mul_packed");

        // The replacement deliberately has no registered derivative. Fresh
        // tracked replay must retain the original Add/Mul saved-value and VJP rules.
        let tracked = tracked_operands();
        let references: Vec<_> = tracked.iter().collect();
        runtime.clear_selected_paths();
        let output = artifact.run(&runtime, &references).unwrap();
        assert_eq!(output[0].to_vec::<f32>().unwrap(), vec![20.0; 1025]);
        output[0]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_slice(&vec![0.5f32; 1025]).unwrap())
                    .with_retain(false),
            )
            .unwrap();
        for (input, expected) in tracked.iter().zip([2.0f32, 2.0, 2.5]) {
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![expected; 1025]
            );
        }
        assert!(
            runtime.selected_paths().iter().all(
                |path| path.name != "example_add_mul_packed" && path.name != "interpreted_tile"
            )
        );

        // Square root is content-total: a deferred NaN operand is legal.
        let deferred = Tensor::from_slice(&vec![-1.0f32; 1025])
            .unwrap()
            .sqrt()
            .unwrap()
            .requires_grad(true)
            .unwrap();
        runtime.clear_selected_paths();
        let deferred_output = artifact
            .run(&runtime, &[&deferred, &tracked[1], &tracked[2]])
            .unwrap();
        assert!(
            runtime.selected_paths().is_empty(),
            "run must not evaluate deferred operands or source kernels"
        );
        assert!(
            deferred_output[0]
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .all(|value| value.is_nan())
        );
        assert!(deferred_output[0].grad().is_none());
        assert!(deferred.grad().is_none());

        let references: Vec<_> = inputs.iter().collect();
        let replay = artifact.run(&runtime, &references).unwrap();
        runtime.cpu_executor().refresh_topology().unwrap();
        runtime.clear_selected_paths();
        assert_eq!(replay[0].to_vec::<f32>().unwrap(), vec![20.0; 1025]);
        assert_eq!(runtime.selected_paths().len(), 2);
        assert!(
            runtime.selected_paths().iter().all(
                |path| path.name != "example_add_mul_packed" && path.name != "interpreted_tile"
            )
        );
    });
}

fn tracked_operands() -> Vec<Tensor> {
    [2.0f32, 3.0, 4.0]
        .into_iter()
        .map(|value| {
            Tensor::from_slice(&vec![value; 1025])
                .unwrap()
                .requires_grad(true)
                .unwrap()
        })
        .collect()
}

#[test]
fn automatic_retained_lowering_accumulates_seeded_gradients_like_source() {
    let runtime = runtime();
    runtime.enter(|| {
        let plain = tracked_operands()
            .into_iter()
            .map(|input| input.detach())
            .collect::<Vec<_>>();
        let source = plain[0].add(&plain[1]).unwrap().mul(&plain[2]).unwrap();
        let artifact = source.executable().unwrap();
        assert_eq!(artifact.plan().kernel().name, "example_add_mul_packed");

        let replay_inputs = tracked_operands();
        let source_inputs = tracked_operands();
        let replay_references: Vec<_> = replay_inputs.iter().collect();
        let source_references: Vec<_> = source_inputs.iter().collect();

        let replay = artifact.run(&runtime, &replay_references).unwrap();
        let source = artifact
            .plan()
            .fusion()
            .unwrap()
            .apply_unfused(&runtime, &source_references)
            .unwrap();
        replay[0].retain_grad().unwrap();
        source[0].retain_grad().unwrap();

        assert_eq!(bits(&replay[0]), bits(&source[0]));
        assert_eq!(replay[0].to_vec::<f32>().unwrap(), vec![20.0; 1025]);
        for (seed, retain, accumulated) in [(0.5f32, true, 0.5f32), (-0.25, false, 0.25)] {
            for output in [&source[0], &replay[0]] {
                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(Tensor::from_slice(&vec![seed; 1025]).unwrap())
                            .with_retain(retain),
                    )
                    .unwrap();
                assert_eq!(
                    output.grad().unwrap().to_vec::<f32>().unwrap(),
                    vec![accumulated; 1025]
                );
            }

            for ((replay, source), derivative) in replay_inputs
                .iter()
                .zip(&source_inputs)
                .zip([4.0f32, 4.0, 5.0])
            {
                assert_eq!(bits(&replay.grad().unwrap()), bits(&source.grad().unwrap()));
                assert_eq!(
                    replay.grad().unwrap().to_vec::<f32>().unwrap(),
                    vec![derivative * accumulated; 1025]
                );
            }
        }

        let before: Vec<_> = replay_inputs
            .iter()
            .map(|input| bits(&input.grad().unwrap()))
            .collect();
        let retained = bits(&replay[0].grad().unwrap());
        runtime.clear_selected_paths();
        for output in [&source[0], &replay[0]] {
            let error = output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(Tensor::ones(&[1025]).unwrap())
                        .with_retain(false),
                )
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Gradient);
            assert_eq!(error.message(), "graph history has already been consumed");
            assert_eq!(bits(&output.grad().unwrap()), retained);
        }
        for ((replay, source), expected) in replay_inputs.iter().zip(&source_inputs).zip(before) {
            assert_eq!(bits(&replay.grad().unwrap()), expected);
            assert_eq!(bits(&source.grad().unwrap()), expected);
        }
        assert!(runtime.selected_paths().is_empty());
    });
}

#[test]
fn automatic_retained_lowering_defers_failure_without_gradient_publication() {
    let runtime = runtime();
    runtime.enter(|| {
        let inputs = tracked_operands();
        let plain: Vec<_> = inputs.iter().map(Tensor::detach).collect();
        let source = plain[0].add(&plain[1]).unwrap().mul(&plain[2]).unwrap();
        let artifact = source.executable().unwrap();
        assert_eq!(artifact.plan().kernel().name, "example_add_mul_packed");

        let references: Vec<_> = inputs.iter().collect();
        let successful = artifact.run(&runtime, &references).unwrap();
        successful[0].retain_grad().unwrap();
        successful[0]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::ones(&[1025]).unwrap())
                    .with_retain(true),
            )
            .unwrap();

        let before: Vec<_> = inputs
            .iter()
            .map(|input| bits(&input.grad().unwrap()))
            .collect();
        let retained = bits(&successful[0].grad().unwrap());

        let indices = Tensor::from_slice(&vec![7i64; 1025]).unwrap();
        let source_operand = Tensor::from_slice(&[1.0f32])
            .unwrap()
            .gather(0, &indices)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let deferred = Tensor::from_slice(&[1.0f32])
            .unwrap()
            .gather(0, &indices)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        runtime.clear_selected_paths();
        let replay = artifact
            .run(&runtime, &[&deferred, &inputs[1], &inputs[2]])
            .unwrap();
        replay[0].retain_grad().unwrap();

        assert!(
            runtime.selected_paths().is_empty(),
            "replay must defer operand evaluation"
        );
        let expected = source_operand
            .add(&inputs[1])
            .unwrap()
            .mul(&inputs[2])
            .unwrap()
            .eval()
            .err()
            .unwrap();
        let actual = replay[0].eval().err().unwrap();

        assert_eq!(expected.kind(), ErrorKind::Index);
        assert_eq!(
            (actual.kind(), actual.message()),
            (expected.kind(), expected.message())
        );

        let actual = replay[0]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::ones(&[1025]).unwrap())
                    .with_retain(false),
            )
            .unwrap_err();

        assert_eq!(
            (actual.kind(), actual.message()),
            (expected.kind(), expected.message())
        );
        assert!(deferred.grad().is_none());
        assert!(replay[0].grad().is_none());
        assert_eq!(bits(&successful[0].grad().unwrap()), retained);
        for (input, expected) in inputs.iter().zip(before) {
            assert_eq!(bits(&input.grad().unwrap()), expected);
        }
    });
}

#[test]
fn automatic_retained_lowering_rejects_stale_leaf_replay_without_publication() {
    let runtime = runtime();
    runtime.enter(|| {
        let mut inputs = tracked_operands();
        let plain: Vec<_> = inputs.iter().map(Tensor::detach).collect();
        let source = plain[0].add(&plain[1]).unwrap().mul(&plain[2]).unwrap();
        let artifact = source.executable().unwrap();
        assert_eq!(artifact.plan().kernel().name, "example_add_mul_packed");

        let references: Vec<_> = inputs.iter().collect();
        let replay = artifact.run(&runtime, &references).unwrap();
        let source = artifact
            .plan()
            .fusion()
            .unwrap()
            .apply_unfused(&runtime, &references)
            .unwrap();

        for output in [&source[0], &replay[0]] {
            output.retain_grad().unwrap();
            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(Tensor::ones(&[1025]).unwrap())
                        .with_retain(true),
                )
                .unwrap();
        }

        let before: Vec<_> = inputs
            .iter()
            .map(|input| bits(&input.grad().unwrap()))
            .collect();

        let stale = inputs[0].clone();
        {
            let _guard = no_grad();
            inputs[0].add_(&Tensor::ones(&[1025]).unwrap()).unwrap();
        }

        let stale_replay = artifact
            .run(&runtime, &[&stale, &inputs[1], &inputs[2]])
            .unwrap();

        let stale_source = stale.add(&inputs[1]).unwrap().mul(&inputs[2]).unwrap();
        stale_replay[0].retain_grad().unwrap();
        stale_source.retain_grad().unwrap();
        runtime.clear_selected_paths();

        for output in [&source[0], &replay[0], &stale_source, &stale_replay[0]] {
            let retained = output.grad().map(|gradient| bits(&gradient));
            let error = output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(Tensor::ones(&[1025]).unwrap())
                        .with_retain(true),
                )
                .unwrap_err();

            assert_eq!(error.kind(), ErrorKind::Gradient);
            assert_eq!(error.message(), "leaf generation changed during recording");
            assert_eq!(output.grad().map(|gradient| bits(&gradient)), retained);
        }

        assert!(runtime.selected_paths().is_empty());
        assert!(stale.grad().is_none());

        for (input, expected) in inputs.iter().zip(before) {
            assert_eq!(bits(&input.grad().unwrap()), expected);
        }

        let references: Vec<_> = inputs.iter().collect();
        let fresh = artifact.run(&runtime, &references).unwrap();
        assert_eq!(fresh[0].to_vec::<f32>().unwrap(), vec![24.0; 1025]);
        fresh[0]
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::ones(&[1025]).unwrap())
                    .with_retain(false),
            )
            .unwrap();
        for (input, expected) in inputs.iter().zip([12.0f32, 12.0, 16.0]) {
            assert_eq!(
                input.grad().unwrap().to_vec::<f32>().unwrap(),
                vec![expected; 1025]
            );
        }
    });
}

#[test]
fn owner_cache_reuses_public_lowering_and_separates_dynamic_shapes() {
    let owner = runtime();
    owner.enter(|| {
        let fusion = definition(&owner, 2, false).unwrap();
        for shape in [[2, 3], [3, 2]] {
            let x = Tensor::ones(&shape).unwrap();
            let y = Tensor::ones(&shape).unwrap();
            let first = fusion.apply(&owner, &[&x, &y, &x]).unwrap();
            let before = owner.plan_cache_stats();
            let second = fusion.apply(&owner, &[&x, &y, &x]).unwrap();
            assert_eq!(bits(&first[0]), bits(&second[0]));
            assert_eq!(owner.plan_cache_stats().generations, before.generations);
            assert_eq!(owner.plan_cache_stats().hits, before.hits + 1);
        }

        assert_eq!(owner.plan_cache_stats().entries, 2);

        // An equivalent declaration cannot inherit a previous rewrite permission.
        for (rewrites, candidates) in [
            (0, FusionLimits::DEFAULT.candidates),
            (FusionLimits::DEFAULT.rewrites, 0),
        ] {
            let mut disabled = FusionBuilder::new(
                &owner,
                FusionLimits {
                    rewrites,
                    candidates,
                    ..FusionLimits::DEFAULT
                },
            );
            let dimensions = [Dimension::Runtime(0), Dimension::Runtime(1)];

            let inputs: Vec<_> = (0..3)
                .map(|_| {
                    disabled
                        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &dimensions)
                        .unwrap()
                })
                .collect();

            let sum = disabled.operation(Add, &inputs[..2]).unwrap()[0];
            let product = disabled.operation(Mul, &[sum, inputs[2]]).unwrap()[0];
            let disabled = disabled.finish(&[product]).unwrap();

            let input = Tensor::ones(&[2, 3]).unwrap();
            owner.clear_selected_paths();
            let before = owner.plan_cache_stats().hits;

            let output = disabled.apply(&owner, &[&input, &input, &input]).unwrap();
            assert_eq!(output[0].to_vec::<f32>().unwrap(), vec![2.0; 6]);
            assert_eq!(owner.plan_cache_stats().hits, before);

            assert!(
                owner
                    .selected_paths()
                    .iter()
                    .all(|path| path.name != "example_add_mul_packed")
            );
        }
    });
}
