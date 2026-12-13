//! Guards of generated device entries: what `device_native` refuses, shape-guard misses on
//! gathered operands, tracked expansion and device lookup by builders.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::kernel::ResourceRequirements;
use train_station::memory::MemoryPolicy;
use train_station::operation::TensorSpec;
use train_station::plan::{
    Choice, CompileOptions, DeclineReason, MissReason, Producer, Specialization,
};
use train_station::runtime::{CpuExecutionOptions, CpuPreparation, CpuThreading, TuningMode};
use train_station::tensor::Layout;
use train_station::{BackwardOptions, ErrorKind, F32_DTYPE, Tensor};

use super::generated::{operands, served, spec};
use super::generated_fixture::{
    Fixture, Mode, bits, chain, fixture, on, tuned_fixture, unfused, values,
};
use super::support::FOREIGN;
use super::tuning::policy;

/// Exact, shape, preparation and direct-entry calls share the same legality boundary.
fn check_schedule_admission(rig: &Fixture, expected: Option<u8>) {
    rig.runtime.enter(|| {
        let definition = chain(&rig.runtime, FOREIGN, false);
        let exact = rig
            .runtime
            .compile(
                &definition,
                served().specialize(Specialization::Exact(Box::from([
                    spec(96),
                    spec(96),
                    spec(96),
                ]))),
            )
            .unwrap();
        let direct = rig.probe.executable.get().unwrap().upgrade().unwrap();
        let shape = rig.runtime.compile(&definition, served()).unwrap();
        let inputs = operands(&rig.device, 96);

        for input in &inputs {
            input.eval().unwrap();
        }

        let inputs = inputs.each_ref();
        let reference = unfused(&rig.runtime, inputs);

        for compiled in [exact, shape] {
            let before = rig.probe.count(|probe| &probe.runs);
            let explained = compiled.explain(&inputs).unwrap();

            assert_eq!(rig.probe.count(|probe| &probe.runs), before);
            assert_eq!(
                explained.choice(),
                expected.map_or(Choice::Fallback, |_| Choice::Variant(0))
            );
            assert_eq!(
                explained.miss(),
                expected.is_none().then_some(MissReason::Schedule)
            );

            for output in [
                compiled.apply(&inputs).unwrap(),
                compiled.run(&rig.runtime, &inputs).unwrap(),
            ] {
                assert_eq!(bits(&rig.runtime, &output[0]), reference);
            }

            assert_eq!(
                rig.probe.count(|probe| &probe.runs) - before,
                2 * usize::from(expected.is_some())
            );

            if let Some(ordinal) = expected {
                assert_eq!(rig.probe.ordinal.load(Ordering::SeqCst), ordinal);
                let paths = rig.runtime.selected_paths();
                let path = paths
                    .iter()
                    .rev()
                    .find(|path| path.name == "generated_device")
                    .unwrap();
                assert_eq!(explained.workers(), path.workers());
                assert_eq!(explained.tile_elements(), path.tile_n());
                assert_eq!(explained.packing(), path.parameters().packing());
            }

            if rig.runtime.tuning_policy().mode() != TuningMode::Disabled {
                rig.runtime.prepare(&compiled, &inputs).unwrap();
                if expected.is_none() {
                    assert_eq!(rig.probe.count(|probe| &probe.runs), before);
                }
            }
        }

        check_direct_admission(rig, (&direct, expected == Some(0)), inputs);

        assert_eq!(
            rig.probe.count(|probe| &probe.waits),
            rig.probe.count(|probe| &probe.runs)
        );
    });
}

fn check_direct_admission(
    rig: &Fixture,
    (direct, admitted): (&Arc<train_station::plan::Executable>, bool),
    inputs: [&Tensor; 3],
) {
    let reference = unfused(&rig.runtime, inputs);

    // A directly held entry has ordinal zero, and must reject it before output checkout
    // even if a compiled set could instead choose a legal alternate or the source.
    let before = rig.runtime.memory_stats();
    let allocated = rig.state.allocated.load(Ordering::SeqCst);
    let runs = rig.probe.count(|probe| &probe.runs);

    for apply in [false, true] {
        let output = if apply {
            direct.apply(&inputs)
        } else {
            direct.run(&rig.runtime, &inputs)
        }
        .unwrap();

        if admitted {
            assert_eq!(bits(&rig.runtime, &output[0]), reference);
        } else {
            for _ in 0..2 {
                assert_eq!(output[0].eval().unwrap_err().kind(), ErrorKind::Catalog);
            }
            assert_eq!(rig.runtime.memory_stats(), before);
            assert_eq!(rig.state.allocated.load(Ordering::SeqCst), allocated);
            assert_eq!(rig.probe.count(|probe| &probe.runs), runs);
        }
    }
}

#[test]
fn generated_schedule_admission_precedes_submission() {
    for mode in [TuningMode::Disabled, TuningMode::Explicit] {
        for (schedules, admitted) in [(2, Some(1)), (2, None), (0, Some(0)), (0, None)] {
            let rig = tuned_fixture(
                8,
                schedules,
                Some(policy().with_mode(mode).with_noise_margin_permille(10_000)),
            );

            if admitted != Some(0) {
                rig.probe.minimums[0].store(128, Ordering::SeqCst);
            }
            if admitted.is_none() {
                rig.probe.minimums[1].store(128, Ordering::SeqCst);
            }

            check_schedule_admission(&rig, admitted);
            assert_eq!(
                rig.probe.ordinal_runs[0].load(Ordering::SeqCst),
                if admitted == Some(0) {
                    rig.probe.count(|probe| &probe.runs)
                } else {
                    0
                }
            );

            if admitted == Some(1) && mode == TuningMode::Explicit {
                assert!(rig.runtime.tuning_stats().trial_runs() > 0);
                assert!(rig.probe.ordinal_runs[1].load(Ordering::SeqCst) > 4);
            }

            if admitted.is_none() {
                assert_eq!(rig.probe.count(|probe| &probe.runs), 0);
                assert_eq!(rig.runtime.tuning_stats().trial_runs(), 0);
            }

            if schedules == 0 {
                assert_eq!(rig.runtime.tuning_stats().trial_runs(), 0);
            }
        }
    }
}

#[test]
fn generated_schedule_admission_precedes_submission_declines_unbound_resources() {
    for cap in [64 * 1024, 4 * 1024 * 1024] {
        for resources in [
            ResourceRequirements::new(1).with_scratch(1024 * 1024, false),
            ResourceRequirements::new(2),
            ResourceRequirements::new(1).with_scratch(0, true),
        ] {
            let rig = tuned_fixture(8, 1, Some(policy()));
            rig.probe.resources[0].set(resources).unwrap();
            rig.runtime
                .set_memory_policy(MemoryPolicy::bounded(cap, 0).unwrap());

            check_schedule_admission(&rig, None);

            assert_eq!(rig.probe.count(|probe| &probe.runs), 0);
            assert_eq!(rig.runtime.tuning_stats().trial_runs(), 0);

            rig.runtime.trim_memory();
            assert_eq!(rig.runtime.memory_stats().backing_charge(), 0);
            assert_eq!(rig.runtime.memory_stats().requested_live_bytes(), 0);
            assert_eq!(
                rig.state.allocated.load(Ordering::SeqCst),
                rig.state.freed.load(Ordering::SeqCst)
            );
        }
    }

    // Unsupported default resources do not hide a viable complete alternate.
    let rig = tuned_fixture(8, 2, Some(policy().with_noise_margin_permille(10_000)));
    rig.probe.resources[0]
        .set(ResourceRequirements::new(1).with_scratch(1024 * 1024, false))
        .unwrap();

    check_schedule_admission(&rig, Some(1));
    assert_eq!(rig.probe.ordinal_runs[0].load(Ordering::SeqCst), 0);
}

#[test]
fn cpu_regions_multiple_outputs_and_strided_exact_layouts_are_refused_by_device_native() {
    let rig = fixture(8);
    rig.probe.set(Mode::Raw);
    rig.runtime.enter(|| {
        // CPU specs: the raw generator is consulted for the exact request and refused; the
        // interpreted tile schedule then serves, exactly as without a generator.
        let mut builder = train_station::plan::Fusion::builder(&rig.runtime);
        let slots: Vec<_> = (0..3)
            .map(|_| {
                builder
                    .input(TensorSpec::new(
                        F32_DTYPE.identity(),
                        Layout::from_shape(&[2048], 4).unwrap(),
                        train_station::runtime::CPU_DEVICE,
                    ))
                    .unwrap()
            })
            .collect();

        let sum = builder
            .operation(train_station::ops::Add, &slots[..2])
            .unwrap()[0];
        let out = builder
            .operation(train_station::ops::Mul, &[sum, slots[2]])
            .unwrap()[0];
        let cpu = builder.finish(&[out]).unwrap();
        let compiled = rig.runtime.compile(&cpu, CompileOptions::new()).unwrap();
        let report = compiled.report().unwrap();

        assert!(report.declined().iter().any(|record| matches!(
            record.reason(),
            DeclineReason::GeneratorFailed {
                kind: ErrorKind::Catalog,
                ..
            }
        )));
        assert!(
            report
                .variants()
                .iter()
                .all(|variant| variant.producer() == Producer::InterpretedTiles)
        );

        let x = Tensor::from_iter(values(2048, 0), &[2048]).unwrap();
        let y = Tensor::from_iter(values(2048, 1), &[2048]).unwrap();
        let z = Tensor::from_iter(values(2048, 2), &[2048]).unwrap();

        rig.runtime.clear_selected_paths();
        let result = compiled.apply(&[&x, &y, &z]).unwrap();

        assert_eq!(
            result[0]
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            x.add(&y)
                .unwrap()
                .mul(&z)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert!(
            rig.runtime
                .selected_paths()
                .iter()
                .all(|path| path.name != "generated_device")
        );
        assert_eq!(rig.probe.count(|probe| &probe.runs), 0);
        assert_eq!(
            rig.probe.count(|probe| &probe.refused),
            1,
            "CPU exact request refused"
        );
        assert_eq!(rig.probe.count(|probe| &probe.built), 0);

        // Two escaping outputs on the device: shape classes need one output.
        let compiled = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, true), served())
            .unwrap();
        assert!(compiled.report().unwrap().variants().is_empty());
        assert!(rig.probe.count(|probe| &probe.refused) >= 2);
        assert_eq!(rig.probe.count(|probe| &probe.built), 0);

        // A strided exact device layout is not packed: the entry cannot serve it.
        rig.probe.set(Mode::Build);
        let flipped = on(&rig.device, &values(30, 0))
            .reshape(&[6, 5])
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let strided = TensorSpec::new(F32_DTYPE.identity(), flipped.layout().clone(), FOREIGN);

        let mut builder = train_station::plan::Fusion::builder(&rig.runtime);
        let slots: Vec<_> = (0..3)
            .map(|_| builder.input(strided.clone()).unwrap())
            .collect();
        let sum = builder
            .operation(train_station::ops::Add, &slots[..2])
            .unwrap()[0];
        let out = builder
            .operation(train_station::ops::Mul, &[sum, slots[2]])
            .unwrap()[0];

        let compiled = rig
            .runtime
            .compile(&builder.finish(&[out]).unwrap(), CompileOptions::new())
            .unwrap();

        let report = compiled.report().unwrap();
        assert!(report.variants().is_empty(), "{:?}", report.declined());
        assert!(report.declined().iter().any(|record| matches!(
            record.reason(),
            DeclineReason::GeneratorFailed {
                kind: ErrorKind::Catalog,
                ..
            }
        )));
        assert_eq!(
            rig.probe.count(|probe| &probe.dropped),
            3,
            "each refused entry (CPU, two outputs, strided) was dropped"
        );
    });
}

#[test]
fn shape_guard_misses_on_gathered_operands_and_hardware_refresh_keeps_the_device_variant() {
    let rig = fixture(8);
    rig.runtime.enter(|| {
        let compiled = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, false), served())
            .unwrap();
        let [x, y, z] = operands(&rig.device, 33);
        let retained = rig.runtime.plan_cache_stats().retained_bytes;

        assert_eq!(
            compiled.explain(&[&x, &y, &z]).unwrap().choice(),
            Choice::Variant(0)
        );

        // A hardware snapshot refresh stales CPU variants (see the lib guard tests) but not device code.
        rig.executor.refresh_topology().unwrap();
        assert_ne!(
            compiled.plan().hardware_epoch(),
            rig.executor.hardware().epoch(),
            "the snapshot the CPU guards compare against has moved"
        );

        let explained = compiled.explain(&[&x, &y, &z]).unwrap();
        assert_eq!(explained.choice(), Choice::Variant(0));
        assert_eq!(explained.miss(), None);

        let refreshed = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, false), served())
            .unwrap();
        assert!(Arc::ptr_eq(&compiled, &refreshed));

        let mut builder = train_station::plan::Fusion::builder(&rig.runtime);
        let input = builder
            .input(TensorSpec::new(
                F32_DTYPE.identity(),
                Layout::from_shape(&[33], 4).unwrap(),
                train_station::runtime::CPU_DEVICE,
            ))
            .unwrap();
        let output = builder
            .operation(train_station::ops::Add, &[input, input])
            .unwrap()[0];
        let cpu = builder.finish(&[output]).unwrap();
        let held_cpu = rig.runtime.compile(&cpu, CompileOptions::new()).unwrap();
        let before = rig.runtime.plan_cache_stats();
        assert_eq!(before.entries, 2);
        let generated = rig.probe.count(|probe| &probe.generated);

        rig.runtime
            .reconfigure_cpu_execution(
                &CpuExecutionOptions::new()
                    .with_max_workers(1)
                    .with_threading(CpuThreading::CallerOnly)
                    .with_preparation(CpuPreparation::Disabled),
            )
            .unwrap();

        assert_eq!(
            compiled.explain(&[&x, &y, &z]).unwrap().choice(),
            Choice::Variant(0)
        );

        let cached = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, false), served())
            .unwrap();
        assert!(Arc::ptr_eq(&compiled, &cached));

        let after = rig.runtime.plan_cache_stats();
        assert_eq!(after.entries, 1);
        assert!(after.retained_bytes >= retained);
        assert!(after.retained_bytes <= before.retained_bytes - held_cpu.report().unwrap().bytes());
        assert_eq!(rig.probe.count(|probe| &probe.generated), generated);

        rig.runtime.clear_selected_paths();
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        let paths = rig.runtime.selected_paths();
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].name, "generated_device");
        assert_eq!(rig.probe.count(|probe| &probe.runs), 1);
        assert_eq!(
            bits(&rig.runtime, &out[0]),
            unfused(&rig.runtime, [&x, &y, &z])
        );

        // A zero-stride operand of the right shape is gathered: the packed-only device
        // variant misses and the complete unfused definition is the fallback.
        let gathered = on(&rig.device, &[1.5]).expand(&[33]).unwrap();
        let explained = compiled.explain(&[&gathered, &y, &z]).unwrap();
        assert_eq!(explained.miss(), Some(MissReason::Gathered));
    });
}

#[test]
fn tracked_device_inputs_expand_to_the_unfused_composition_with_exact_gradients() {
    let rig = fixture(8);
    rig.runtime.enter(|| {
        let compiled = rig
            .runtime
            .compile(&chain(&rig.runtime, FOREIGN, false), served())
            .unwrap();
        assert_eq!(compiled.report().unwrap().variants().len(), 1);

        let ramp = |salt: usize| -> Vec<f32> {
            (0..6)
                .map(|index| (index + salt) as f32 * 0.5 - 1.25)
                .collect()
        };
        let track = |salt| on(&rig.device, &ramp(salt)).requires_grad(true).unwrap();
        let (x, y, z) = (track(0), track(1), track(2));

        let out = compiled.apply(&[&x, &y, &z]).unwrap().remove(0);
        assert_eq!(
            rig.probe.count(|probe| &probe.runs),
            0,
            "recorded calls never run the entry"
        );

        let seed: Vec<f32> = (0..6).map(|index| 1.5 - index as f32 * 0.25).collect();
        out.backward_with(
            BackwardOptions::new()
                .with_seed(on(&rig.device, &seed))
                .with_retain(false),
        )
        .unwrap();

        let expected = |op: &dyn Fn(usize) -> f32| -> Vec<u32> {
            (0..6).map(|index| op(index).to_bits()).collect()
        };

        let (xs, ys, zs) = (ramp(0), ramp(1), ramp(2));
        let grad_sum = expected(&|i| seed[i] * zs[i]);
        assert_eq!(bits(&rig.runtime, &x.grad().unwrap()), grad_sum);
        assert_eq!(bits(&rig.runtime, &y.grad().unwrap()), grad_sum);
        assert_eq!(
            bits(&rig.runtime, &z.grad().unwrap()),
            expected(&|i| seed[i] * (xs[i] + ys[i]))
        );
        assert_eq!(rig.probe.count(|probe| &probe.runs), 0);
    });
}

#[test]
fn a_builder_names_registered_devices_so_later_providers_can_find_their_instance() {
    use train_station::runtime::{CPU_DEVICE, DeviceIdentity, MemoryDomain};
    use train_station::{BuiltinCpuProvider, Runtime};

    use super::support::{Fake, State};

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    assert_eq!(builder.registered_device(FOREIGN), None);

    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::new(State::default())))
        .unwrap();

    assert_eq!(builder.registered_device(FOREIGN), Some(device));
    assert_eq!(
        builder
            .registered_device(CPU_DEVICE)
            .map(|cpu| cpu.identity()),
        Some(CPU_DEVICE)
    );

    let unknown =
        DeviceIdentity::new("other", "1.0.0", "none").with_memory_domain(MemoryDomain::Device);
    assert_eq!(builder.registered_device(unknown), None);
}
