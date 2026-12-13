use crate::contract::{RangeKind, RangePlacement, TypedArange};
use crate::correctness::arange_typed::ArangeScenario;
use crate::correctness::arange_typed::format::Format;
use crate::worker::CandidateRegistry;

fn scenario(kind: RangeKind, bounds: [f64; 3]) -> ArangeScenario {
    let source = Format::of(RangeKind::F64).unwrap();
    let target = Format::of(kind).unwrap();
    let bits =
        bounds.map(|value| u128::from(target.round(source.decode(value.to_bits()).unwrap())));
    ArangeScenario::new(
        TypedArange::try_new(kind, bits, (Some(kind), RangePlacement::Unplaced)).unwrap(),
    )
    .unwrap()
}

#[test]
fn real_arange_cells_cover_empty_singleton_tail_signed_zero_and_subnormal_bounds() {
    let registry = CandidateRegistry::seed().unwrap();
    for kind in [RangeKind::F64, RangeKind::F16, RangeKind::Bf16] {
        let tiny = match kind {
            RangeKind::F16 => 2f64.powi(-24),
            RangeKind::Bf16 => 2f64.powi(-133),
            _ => f64::from_bits(1),
        };
        for bounds in [
            [0.0, 0.0, 1.0],
            [-0.0, 1.0, 1.0],
            [-2.0, 2.25, 0.25],
            [0.0, 3.0 * tiny, tiny],
        ] {
            let scenario = scenario(kind, bounds);
            let actual =
                crate::correctness::arange_typed::tests::invoke(&registry, &scenario.request);
            assert!(scenario.judge(&actual), "{}", scenario.name());

            let crate::correctness::arange_typed::Expected::Values { count, bytes } =
                scenario.expected
            else {
                panic!("valid range");
            };
            assert_eq!(bytes.len(), count * kind.dtype().element_stride());
        }
    }
}

#[test]
fn real_arange_outputs_are_invariant_across_forced_teams() {
    use train_station::kernel::DispatchMode;
    use train_station::runtime::CpuExecutionOptions;
    use train_station::{BuiltinCpuProvider, Runtime};

    let registry = CandidateRegistry::seed().unwrap();
    for kind in [RangeKind::F64, RangeKind::F16, RangeKind::Bf16] {
        let scenario = scenario(kind, [0.0, 32.0, 2f64.powi(-11)]);

        for workers in [1, 2] {
            if workers == 2 && !cfg!(feature = "parallel") {
                continue;
            }

            let runtime = Runtime::builder()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(2))
                .dispatch_trace_limit(4)
                .dispatch_mode(DispatchMode::force_schedule(
                    ("arange_cpu", "1.0.0"),
                    (
                        if workers == 1 {
                            "serial-scalar-cleanup"
                        } else {
                            "team2-scalar-cleanup"
                        },
                        workers,
                    ),
                ))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                crate::correctness::arange_typed::tests::invoke(&registry, &scenario.request)
            });
            assert!(
                scenario.judge(&actual),
                "{} team {workers}",
                scenario.name()
            );
            assert!(
                runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.workers() == workers)
            );
        }
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn real_arange_native_probes_match_exact_dyadic_ranges_in_every_new_dtype() {
    for kind in [RangeKind::F64, RangeKind::F16, RangeKind::Bf16] {
        for bounds in [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [-2.0, 2.25, 0.25]] {
            let scenario = scenario(kind, bounds);
            let native = crate::worker::probe_native_case(
                &scenario.case_request("arange-real-probe").unwrap(),
                crate::worker::ProtocolLimits::default(),
            )
            .unwrap();
            assert!(scenario.judge(&native), "{}: {native:?}", scenario.name());
        }
    }
}
