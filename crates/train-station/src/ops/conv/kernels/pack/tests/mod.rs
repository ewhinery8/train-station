use std::marker::PhantomData;

use super::{Cursor, Kind, LeftPanel, Operand, Task};
use crate::ops::conv::{ConvOptions, ConvPadding, Geometry};
use crate::{BackwardOptions, BuiltinCpuProvider, DispatchMode, Runtime, Tensor};

fn task(values: &[f32]) -> Task<'_> {
    let geometry = Geometry::new(
        &[2, 4, 5, 7],
        &[6, 2, 3, 3],
        ConvOptions::new()
            .with_groups(2)
            .with_padding(ConvPadding::Zeros([2, 2])),
    )
    .unwrap();
    let operand = Operand {
        address: values.as_ptr().cast(),
        borrow: PhantomData,
        strides: [4 * 5 * 7 * 4, 5 * 7 * 4, 7 * 4, 4],
    };

    Task {
        geometry,
        kind: Kind::Forward,
        left: operand,
        right: operand,
        bias: None,
    }
}

#[test]
fn nchw_run_packing_preserves_every_k_slot_padding_tail_group_and_offset_bits() {
    let patterns = [
        0,
        0x8000_0000,
        1,
        0x007f_ffff,
        0x3e80_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_1234,
    ];

    let values: Vec<_> = (0..281)
        .map(|index| f32::from_bits(patterns[index % patterns.len()]))
        .collect();

    let mut task = task(&values[1..]);
    for dilation in [1, 2] {
        task.geometry.dilation[0] = dilation;
        for group in 0..2 {
            for row in 0..task.dimensions().0 {
                let position = Cursor::new(row, task.row_shape()).index;
                for k0 in 0..18 {
                    for klen in [1, 2, 3, 7, 18 - k0]
                        .into_iter()
                        .filter(|&length| length <= 18 - k0)
                    {
                        let sentinel = f32::from_bits(0x7fa0_1234);
                        let mut packed = vec![sentinel; klen * 4];

                        // SAFETY: lane two owns klen slots inside this initialized four-lane panel.
                        assert!(unsafe {
                            task.pack_nchw_runs(
                                (group, position),
                                LeftPanel {
                                    dest: packed.as_mut_ptr().add(2),
                                    k0,
                                    klen,
                                    rows: 4,
                                },
                            )
                        });

                        let mut cursor = Cursor::new(k0, task.k_shape());
                        for term in 0..klen {
                            assert_eq!(
                                packed[term * 4 + 2].to_bits(),
                                task.left_value(group, (position, cursor.index)).to_bits()
                            );
                            for lane in [0, 1, 3] {
                                assert_eq!(packed[term * 4 + lane].to_bits(), sentinel.to_bits());
                            }
                            cursor.advance();
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn nchw_run_guard_preserves_other_layouts_dilation_adjoints_and_scoped_default() {
    let values = vec![0.25; 280];
    let original = task(&values);

    for kind in [Kind::Input, Kind::Weight] {
        let mut task = original;
        task.kind = kind;
        let mut packed = [123.0];

        // SAFETY: the one-element panel is exclusive; every changed guard refuses before writing.
        assert!(!unsafe {
            task.pack_nchw_runs(
                (0, [0; 3]),
                LeftPanel {
                    dest: packed.as_mut_ptr(),
                    k0: 0,
                    klen: 1,
                    rows: 1,
                },
            )
        });
        assert_eq!(packed, [123.0]);
    }
    for (stride, dilation) in [(8, 1), (4, 2)] {
        let mut task = original;
        task.left.strides[3] = stride;
        task.geometry.dilation[1] = dilation;
        let mut packed = [123.0];

        // SAFETY: guarded refusal cannot access the source or panel.
        assert!(!unsafe {
            task.pack_nchw_runs(
                (0, [0; 3]),
                LeftPanel {
                    dest: packed.as_mut_ptr(),
                    k0: 0,
                    klen: 1,
                    rows: 1,
                },
            )
        });
        assert_eq!(packed, [123.0]);
    }

    assert!(!crate::ops::conv::nchw_run_packing());
    let panic = std::panic::catch_unwind(|| {
        crate::ops::conv::with_nchw_run_packing(true, || {
            assert!(crate::ops::conv::nchw_run_packing());
            crate::ops::conv::with_nchw_run_packing(false, || {
                assert!(!crate::ops::conv::nchw_run_packing())
            });
            assert!(crate::ops::conv::nchw_run_packing());
            panic!("restore scoped trial");
        })
    });
    assert!(panic.is_err());
    assert!(!crate::ops::conv::nchw_run_packing());
}

fn convolution(run_pack: bool, workers: u32, layout: u8) -> Vec<Vec<u32>> {
    let packed = crate::ops::shared::simd::Isa::Avx2.host_available();
    let mode = if packed {
        DispatchMode::force_schedule(
            ("conv2d_cpu_avx2", "1.0.0"),
            (
                if workers == 1 {
                    "conv-serial-avx2"
                } else {
                    "conv-team4-avx2"
                },
                workers,
            ),
        )
    } else {
        DispatchMode::force("conv2d_cpu_scalar", "1.0.0")
    };

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(mode)
        .build()
        .unwrap();

    runtime.enter(|| {
        crate::ops::conv::with_nchw_run_packing(run_pack, || {
            let input = if layout == 1 {
                Tensor::from_iter(
                    (0..2 * 4 * 8 * 9).map(|index| (index % 17) as f32 / 8.0 - 1.0),
                    &[2, 4, 8, 9],
                )
                .unwrap()
                .narrow(0, 1, 1)
                .unwrap()
            } else {
                let input = Tensor::from_iter(
                    (0..4 * 8 * 9).map(|index| (index % 17) as f32 / 8.0 - 1.0),
                    if layout == 2 {
                        &[1, 8, 9, 4]
                    } else {
                        &[1, 4, 8, 9]
                    },
                )
                .unwrap();
                if layout == 2 {
                    input.permute(&[0, 3, 1, 2]).unwrap()
                } else {
                    input
                }
            }
            .requires_grad(true)
            .unwrap();
            let weight = Tensor::from_iter(
                (0..6 * 2 * 3 * 3).map(|index| (index % 11) as f32 / 16.0 - 0.25),
                &[6, 2, 3, 3],
            )
            .unwrap()
            .requires_grad(true)
            .unwrap();

            let output = input
                .conv2d(
                    &weight,
                    None,
                    ConvOptions::new()
                        .with_groups(2)
                        .with_padding(ConvPadding::Zeros([1, 1])),
                )
                .unwrap();
            let seed = Tensor::from_iter(
                (0..output.numel()).map(|index| (index % 7) as f32 / 8.0 - 0.375),
                output.shape(),
            )
            .unwrap();
            output
                .backward_with(BackwardOptions::new().with_seed(seed))
                .unwrap();

            [output, input.grad().unwrap(), weight.grad().unwrap()]
                .into_iter()
                .map(|tensor| {
                    tensor
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect()
                })
                .collect()
        })
    })
}

#[test]
fn nchw_run_trial_preserves_seeded_forward_and_adjoint_bits_with_ranked_workers() {
    for workers in [1, 4] {
        if workers > 1
            && (!cfg!(feature = "parallel")
                || !crate::ops::shared::simd::Isa::Avx2.host_available())
        {
            continue;
        }
        for layout in 0..3 {
            assert_eq!(
                convolution(false, workers, layout),
                convolution(true, workers, layout)
            );
        }
    }
}
