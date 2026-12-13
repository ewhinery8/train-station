#![cfg(not(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
)))]
//! Targets without the Linux x86-64 LP64 emitter: the opt-in provider installs, every generator
//! request declines before any effect and the complete definition runs.
use std::sync::Arc;

use train_station::plan::{
    CompileOptions, DeclineReason, NativeAddMulProvider, NativeProbe, NativeTier,
};
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

#[test]
fn unsupported_targets_decline_before_any_effect_and_run_the_whole_definition() {
    let probe = NativeProbe::new();
    let provider = NativeAddMulProvider::try_new(2)
        .unwrap()
        .with_probe(Arc::clone(&probe));
    let runtime = Runtime::builder()
        .cpu_execution(
            CpuExecutionOptions::new()
                .with_max_workers(1)
                .with_threading(CpuThreading::CallerOnly),
        )
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(provider.clone())
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let compiled = runtime
            .compile(
                &provider.definition(&runtime).unwrap(),
                CompileOptions::new(),
            )
            .unwrap();

        assert!(
            compiled
                .report()
                .unwrap()
                .declined()
                .iter()
                .any(|record| matches!(
                    record.reason(),
                    DeclineReason::Generator {
                        reason: "native emission requires Linux x86-64 LP64 System V ABI",
                        ..
                    }
                ))
        );

        let make = |scale: f32| {
            Tensor::from_iter((0..2048).map(|index| index as f32 * scale - 1.0), &[32, 64]).unwrap()
        };
        let (x, y, z) = (make(0.25), make(-0.5), make(0.125));
        let out = compiled.apply(&[&x, &y, &z]).unwrap();
        let expected = x.add(&y).unwrap().mul(&z).unwrap();

        assert_eq!(
            out[0].to_vec::<f32>().unwrap(),
            expected.to_vec::<f32>().unwrap()
        );
    });

    assert!(probe.generated() >= 1);
    assert_eq!((probe.mapped(), probe.released(), probe.runs()), (0, 0, 0));
    assert_eq!(probe.last_address(), 0);

    for tier in [NativeTier::Avx2, NativeTier::Sse2] {
        assert!(probe.code(tier).is_none(), "no machine code was emitted");
    }
}
