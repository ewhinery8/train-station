//! Failure injection and eviction of the native emitter: a refused or failed build leaves no
//! mapping and runs the whole fallback; an executing invocation keeps its code and constants
//! mapped across eviction, and the last owner unmaps.
#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_pointer_width = "64",
    target_abi = ""
))]
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::kernel::{KernelInput, KernelOutput};
use crate::memory::vm::{FAIL_MAPPING, FAIL_PROTECT};
use crate::operation::TensorSpec;
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    Applicability, CompileLimits, CompileOptions, DeclineReason, Extension, Generation,
    GenerationRequest, Generator, GeneratorIdentity, GeneratorSpec, Producer, SpecializationPolicy,
    compile::tests::{add_mul, builder_with, ordinary, ramp},
    native::x86::{FAIL_EMISSION, build},
    native::{NativeAddMulProvider, NativeProbe, NativeTier},
};
use crate::runtime::{CPU_DEVICE, CpuFeatures, CpuThreading, ProviderIdentity};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, ErrorKind, F32_DTYPE, Runtime, TensorError};

fn everything_served() -> CompileOptions {
    CompileOptions::new().limits(CompileLimits {
        min_elements: 1,
        ..CompileLimits::DEFAULT
    })
}

fn runtime_with_provider(probe: &Arc<NativeProbe>, cache_entries: usize) -> Runtime {
    builder_with(CpuThreading::CallerOnly, CpuFeatures::detect())
        .plan_cache_limit(cache_entries, 8 * 1024 * 1024)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(
            NativeAddMulProvider::try_new(2)
                .unwrap()
                .with_probe(Arc::clone(probe)),
        )
        .unwrap()
        .build()
        .unwrap()
}

/// The permission string of the mapping starting at `address`, from the process map.
fn permissions(address: usize) -> Option<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    maps.lines().find_map(|line| {
        let (range, rest) = line.split_once(' ')?;
        let (start, _) = range.split_once('-')?;
        (usize::from_str_radix(start, 16).ok()? == address)
            .then(|| rest.split(' ').next().unwrap().to_owned())
    })
}

#[test]
fn mapping_permission_and_emission_failures_leave_no_mapping_and_run_the_whole_fallback() {
    type Inject = fn();
    let cases: [(&str, Inject, usize, &str); 3] = [
        (
            "mapping",
            || FAIL_MAPPING.with(|flag| flag.set(true)),
            0,
            "the native build failed: injected virtual-memory acquisition failure",
        ),
        (
            "permission",
            || FAIL_PROTECT.with(|flag| flag.set(true)),
            1,
            "the host does not permit executable memory: injected mprotect failure",
        ),
        (
            "emission",
            || FAIL_EMISSION.with(|flag| flag.set(true)),
            0,
            "the native build failed: injected emission failure",
        ),
    ];
    for (name, inject, mapped, cause) in cases {
        let probe = NativeProbe::new();
        let runtime = runtime_with_provider(&probe, 8);
        runtime.enter(|| {
            let provider = NativeAddMulProvider::try_new(2).unwrap();
            let definition = provider.definition(&runtime).unwrap();
            assert_eq!(probe.refusal(), None, "{name}: nothing refused yet");

            inject();
            let compiled = runtime.compile(&definition, everything_served()).unwrap();
            let report = compiled.report().unwrap();

            assert!(
                report
                    .variants()
                    .iter()
                    .all(|variant| !matches!(variant.producer(), Producer::Generator(_))),
                "{name}: no native variant"
            );

            let reason = report
                .declined()
                .iter()
                .map(|record| record.reason())
                .find(|reason| {
                    matches!(
                        reason,
                        DeclineReason::Generator { .. } | DeclineReason::GeneratorFailed { .. }
                    )
                })
                .unwrap_or_else(|| panic!("{name}: a recorded generator decline"));

            match (name, reason) {
                ("mapping", DeclineReason::GeneratorFailed { kind, .. }) => {
                    assert_eq!(kind, ErrorKind::Allocation);
                }
                ("emission", DeclineReason::GeneratorFailed { kind, .. }) => {
                    assert_eq!(kind, ErrorKind::Catalog);
                }
                ("permission", DeclineReason::Generator { reason, .. }) => {
                    assert_eq!(reason, "the host does not permit executable memory");
                }
                other => panic!("{name}: unexpected {other:?}"),
            }

            assert_eq!(probe.mapped(), mapped, "{name}");
            assert_eq!(
                probe.live(),
                0,
                "{name}: code mapped before the failure is unmapped"
            );
            assert_eq!(
                probe.refusal(),
                Some(cause),
                "{name}: the native cause survives the fallback"
            );

            let (x, y, z) = (
                ramp(&[40, 40], 0.25),
                ramp(&[40, 40], -0.5),
                ramp(&[40, 40], 0.125),
            );
            let out = compiled.apply(&[&x, &y, &z]).unwrap();

            assert_eq!(
                bits(&out[0]),
                ordinary(&x, &y, &z),
                "{name}: whole fallback"
            );
            assert_eq!(probe.runs(), 0, "{name}");

            // The failure was consumed; the next compilation emits and runs native code.
            let limits = CompileLimits {
                min_elements: 1,
                variants: 5,
                ..CompileLimits::DEFAULT
            };
            let again = runtime
                .compile(&definition, CompileOptions::new().limits(limits))
                .unwrap();

            assert!(matches!(
                again.report().unwrap().variants()[0].producer(),
                Producer::Generator(_)
            ));

            let (x2, y2, z2) = (
                ramp(&[8, 8], 0.5),
                ramp(&[8, 8], -0.25),
                ramp(&[8, 8], 0.75),
            );
            assert_eq!(
                bits(&again.apply(&[&x2, &y2, &z2]).unwrap()[0]),
                ordinary(&x2, &y2, &z2)
            );

            assert_eq!(
                probe.runs(),
                1,
                "{name}: the next compilation runs native code"
            );
            assert_eq!(
                probe.refusal(),
                Some(cause),
                "{name}: the first cause stays"
            );
        });
    }
}

/// Builds a real entry for a request whose region the core rejects for native wrapping.
struct RejectedBinding(Arc<NativeProbe>);
impl Generator for RejectedBinding {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        let Ok(entry) = build(NativeTier::Sse2, Some(&self.0)) else {
            panic!("the host maps and seals executable memory in this test");
        };
        Ok(Generation::Built(
            request.native(entry, Applicability { packed_only: true })?,
        ))
    }
}

#[test]
fn a_rejected_binding_drops_the_entry_and_unmaps_its_code() {
    let probe = NativeProbe::new();
    let mut builder = builder_with(CpuThreading::CallerOnly, CpuFeatures::detect())
        .install(BuiltinCpuProvider)
        .unwrap();

    builder
        .register_generator(
            GeneratorSpec {
                identity: GeneratorIdentity {
                    name: "rejected_binding",
                    version: "1",
                },
                provider: ProviderIdentity::of::<RejectedBinding>("1"),
                priority: 5,
            },
            RejectedBinding(Arc::clone(&probe)),
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        // A packed-only entry cannot serve strided exact layouts: core rejects the built
        // executable after the generator returned it.
        let definition = add_mul(&runtime, 2, false);

        let spec = |tensor: &crate::Tensor| {
            TensorSpec::new(
                tensor.dtype().identity(),
                tensor.layout().clone(),
                tensor.device().identity(),
            )
        };

        let flipped = ramp(&[5, 6], 0.25).transpose(0, 1).unwrap();
        let (y, z) = (ramp(&[6, 5], -0.5), ramp(&[6, 5], 0.125));

        let options =
            CompileOptions::new().specialize(crate::plan::Specialization::Exact(Box::from([
                spec(&flipped),
                spec(&y),
                spec(&z),
            ])));

        let compiled = runtime.compile(&definition, options).unwrap();

        assert_eq!(
            bits(&compiled.apply(&[&flipped, &y, &z]).unwrap()[0]),
            ordinary(&flipped, &y, &z)
        );
        assert!(
            compiled
                .report()
                .unwrap()
                .declined()
                .iter()
                .any(|record| matches!(
                    record.reason(),
                    DeclineReason::GeneratorFailed {
                        kind: ErrorKind::Catalog,
                        ..
                    }
                ))
        );
    });

    assert_eq!(probe.mapped(), 1, "the entry was built and mapped");
    assert_eq!(
        probe.live(),
        0,
        "and unmapped when the binding was rejected"
    );
}

#[test]
fn eviction_while_an_invocation_executes_keeps_code_and_constants_until_the_last_owner() {
    let probe = NativeProbe::new();
    let runtime = runtime_with_provider(&probe, 1);
    let provider = NativeAddMulProvider::try_new(2).unwrap();

    runtime.enter(|| {
        let definition = provider.definition(&runtime).unwrap();
        let first = runtime.compile(&definition, everything_served()).unwrap();

        let Extension::Variants(set) = &first.plan.extension else {
            unreachable!("a compiled definition holds variants");
        };

        let variant = Arc::clone(&set.variants[0].executable);
        assert!(matches!(variant.plan.extension, Extension::Native(_)));

        let address = probe.last_address();
        assert_eq!(permissions(address).as_deref(), Some("r-xp"));

        probe.hold.armed.store(true, Ordering::SeqCst);

        // 13 elements: the AVX2 masked tail (or the SSE2 scalar tail) runs after the pause,
        // so it reads the lane constant that lives in the mapping.
        let count = 13usize;

        let worker = std::thread::spawn(move || {
            let spec = TensorSpec::new(
                F32_DTYPE.identity(),
                Layout::from_shape(&[1, count], 4).unwrap(),
                CPU_DEVICE,
            );

            let left: Vec<f32> = (0..count).map(|index| index as f32 * 0.25 - 1.0).collect();
            let right: Vec<f32> = (0..count).map(|index| index as f32 * -0.5 - 1.0).collect();
            let scale: Vec<f32> = (0..count).map(|index| index as f32 * 0.125 - 1.0).collect();
            let mut output = vec![0.0f32; count];

            // SAFETY: initialized inputs and one exclusive output cover the dense layout and
            // stay alive until the synchronous call returns.
            let (inputs, mut outputs) = unsafe {
                (
                    [&left, &right, &scale].map(|data| {
                        KernelInput::new(spec.as_borrowed(), data.as_ptr().cast(), count * 4)
                    }),
                    [KernelOutput::new(
                        spec.as_borrowed(),
                        output.as_mut_ptr().cast(),
                        count * 4,
                    )],
                )
            };

            let Extension::Native(native) = &variant.plan.extension else {
                unreachable!("the variant is native");
            };
            native.entry.run(&inputs, &mut outputs).unwrap();

            let expected: Vec<f32> = (0..count)
                .map(|index| (left[index] + right[index]) * scale[index])
                .collect();

            drop(variant);
            (output, expected)
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !probe.hold.entered.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the invocation never started"
            );
            std::thread::yield_now();
        }

        // The invocation is inside `run`, before the emitted call. Evict its artifact and
        // drop every other owner.
        let second = runtime
            .compile(
                &definition,
                everything_served().policy(SpecializationPolicy::Disabled),
            )
            .unwrap();

        assert!(runtime.plan_cache_stats().evictions >= 1);

        drop(first);
        drop(second);

        assert_eq!(
            probe.released(),
            0,
            "the executing invocation still owns the code"
        );
        assert_eq!(
            permissions(address).as_deref(),
            Some("r-xp"),
            "still mapped"
        );

        probe.hold.release.store(true, Ordering::SeqCst);
        let (output, expected) = worker.join().unwrap();

        assert_eq!(
            output
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "the code and its constant ran correctly after eviction"
        );
        assert_eq!(
            probe.released(),
            1,
            "the last owner's drop unmapped the code"
        );
        assert_eq!(permissions(address), None);
    });
}
