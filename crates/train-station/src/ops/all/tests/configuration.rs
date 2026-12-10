//! Early and late decisive elements, lane tails, and fused truth under forced CPU kernels.

use crate::dtype::{Bf16, Bool, C64, C128, F16};
use crate::kernel::DispatchMode;
use crate::ops::all::tests::bytes;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

#[test]
fn truth_is_bitwise_invariant_across_available_isa_entries_and_early_out_positions() {
    for family in ["all", "any"] {
        for (isa, suffix) in [
            (None, "scalar"),
            (Some(Isa::Sse), "sse"),
            (Some(Isa::Avx2), "avx2"),
        ] {
            if isa.is_some_and(|isa| !isa.host_available()) {
                continue;
            }

            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(DispatchMode::force_schedule(
                    (format!("{family}_cpu_{suffix}"), "1.0.0"),
                    ("serial-reduction-tree", 1),
                ))
                .build()
                .unwrap();

            runtime.enter(|| {
                for count in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 4097] {
                    for position in [None, Some(0), Some(count - 1)] {
                        let every = family == "all";
                        let flags: Vec<_> = (0..count)
                            .map(|index| {
                                if position == Some(index) {
                                    !every
                                } else {
                                    every
                                }
                            })
                            .collect();

                        for input in inputs(&flags) {
                            let output = if every { input.all() } else { input.any() }.unwrap();
                            let expected = if every {
                                flags.iter().all(|&flag| flag)
                            } else {
                                flags.iter().any(|&flag| flag)
                            };
                            assert_eq!(
                                bytes(&output),
                                [u8::from(expected)],
                                "{family}/{suffix}/{count}/{position:?}"
                            );
                        }
                    }
                }
            });
        }
    }
}

fn inputs(flags: &[bool]) -> [Tensor; 9] {
    let shape = &[flags.len()];
    [
        Tensor::from_iter(flags.iter().map(|&flag| Bool::from_bool(flag)), shape).unwrap(),
        Tensor::from_iter(
            flags.iter().map(|&flag| if flag { 128u8 } else { 0 }),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags
                .iter()
                .map(|&flag| if flag { f32::from_bits(1) } else { -0.0 }),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags
                .iter()
                .map(|&flag| if flag { f64::from_bits(1) } else { -0.0 }),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags.iter().map(|&flag| if flag { i128::MIN } else { 0 }),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags
                .iter()
                .map(|&flag| F16::from_bits(if flag { 1 } else { 0x8000 })),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags
                .iter()
                .map(|&flag| Bf16::from_bits(if flag { 1 } else { 0x8000 })),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags
                .iter()
                .map(|&flag| C64::new(-0.0, if flag { f32::from_bits(1) } else { -0.0 })),
            shape,
        )
        .unwrap(),
        Tensor::from_iter(
            flags
                .iter()
                .map(|&flag| C128::new(-0.0, if flag { f64::from_bits(1) } else { -0.0 })),
            shape,
        )
        .unwrap(),
    ]
}

#[cfg(feature = "parallel")]
#[test]
fn teams_fold_fused_truth_over_whole_and_multi_axis_rows() {
    use crate::runtime::CpuExecutionOptions;

    for family in ["all", "any"] {
        for workers in [2, 4] {
            let schedule = if workers == 2 {
                "team2-reduction-tree"
            } else {
                "team4-reduction-tree"
            };

            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_mode(DispatchMode::force_schedule(
                    (format!("{family}_cpu_scalar"), "1.0.0"),
                    (schedule, workers),
                ))
                .build()
                .unwrap();

            if runtime.cpu_executor().worker_capacity() < workers as usize {
                continue;
            }

            runtime.enter(|| {
                let every = family == "all";
                let count = 4 * 65_537;
                let flags: Vec<_> = (0..count)
                    .map(|index| {
                        if index == 0 || index == count - 1 {
                            !every
                        } else {
                            every
                        }
                    })
                    .collect();

                for input in inputs(&flags) {
                    let whole = if every { input.all() } else { input.any() }.unwrap();
                    assert_eq!(bytes(&whole), [u8::from(!every)]);
                    let shaped = input.reshape(&[2, 2, 65_537]).unwrap();
                    let rows = if every {
                        shaped.all_dims(&crate::ReduceOptions::new([0, 2], false))
                    } else {
                        shaped.any_dims(&crate::ReduceOptions::new([0, 2], false))
                    }
                    .unwrap();
                    assert_eq!(bytes(&rows), [u8::from(!every); 2]);
                }
            });
        }
    }
}
