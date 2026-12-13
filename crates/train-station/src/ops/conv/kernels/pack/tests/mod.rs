use std::marker::PhantomData;

use super::{Cursor, Kind, LeftPanel, Operand, Panel, Task};
use crate::kernel::DispatchMode;
use crate::ops::conv::{ConvOptions, ConvPadding, Geometry};
use crate::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor};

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

/// Distinct finite values with signed zeros, subnormals, infinities and a NaN mixed in.
fn distinct(count: usize) -> Vec<f32> {
    let special = [0, 0x8000_0000, 1, 0x7f80_0000, 0xff80_0000, 0x7fc0_1234];
    (0..count)
        .map(|index| {
            f32::from_bits(if index % 13 == 5 {
                special[index / 13 % special.len()]
            } else {
                0x3f80_0000 + index as u32
            })
        })
        .collect()
}

fn operand(values: &[f32], shape: [usize; 4], channels_last: bool) -> Operand<'_> {
    let [_, channels, height, width] = shape;
    let strides = if channels_last {
        [
            height * width * channels * 4,
            4,
            width * channels * 4,
            channels * 4,
        ]
    } else {
        [
            channels * height * width * 4,
            height * width * 4,
            width * 4,
            4,
        ]
    };
    assert!(values.len() > shape.iter().product::<usize>());

    Operand {
        // One element in: sources are not assumed to start an allocation.
        address: values[1..].as_ptr().cast(),
        borrow: PhantomData,
        strides: strides.map(|stride| stride as isize),
    }
}

fn assert_run_panels(task: Task<'_>, left: bool) {
    let (rows, columns, k) = task.dimensions();
    let extent = if left { rows } else { columns };
    let sentinel = f32::from_bits(0x7fa0_4321);

    for group in 0..task.geometry.groups {
        for lanes in [1, 2, 3, 6].into_iter().filter(|&lanes| lanes <= extent) {
            for first in 0..=extent - lanes {
                for (k0, klen) in [(0, k), (1, k - 1), (k / 2, k - k / 2), (k - 1, 1), (2, 3)] {
                    if klen == 0 || k0 + klen > k {
                        continue;
                    }
                    let mut packed = vec![sentinel; lanes * klen + 2];
                    let panel = Panel {
                        dest: packed[1..].as_mut_ptr(),
                        first,
                        lanes,
                        k0,
                        klen,
                    };

                    // SAFETY: the panel owns lanes*klen slots between two guard slots, and
                    // its rows, columns and K terms are inside the task's dimensions.
                    unsafe {
                        if left {
                            task.pack_left(group, panel);
                        } else {
                            task.pack_right(group, panel);
                        }
                    }

                    assert_eq!(packed[0].to_bits(), sentinel.to_bits());
                    assert_eq!(packed[lanes * klen + 1].to_bits(), sentinel.to_bits());
                    for term in 0..klen {
                        let index = Cursor::new(k0 + term, task.k_shape()).index;
                        for lane in 0..lanes {
                            let expected = if left {
                                let row = Cursor::new(first + lane, task.row_shape()).index;
                                task.left_value(group, (row, index))
                            } else {
                                task.right_value(group, (index, first + lane))
                            };
                            assert_eq!(
                                packed[1 + term * lanes + lane].to_bits(),
                                expected.to_bits(),
                                "{:?} left {left} group {group} lanes {lanes} first {first} \
                                 k0 {k0} term {term} lane {lane} {:?}",
                                task.kind,
                                task.geometry,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn run_packing_matches_every_element_of_the_virtual_left_and_right_matrices() {
    let options = [
        ([1, 1], [1, 1], [2, 2]),
        ([1, 1], [1, 1], [0, 0]),
        ([2, 1], [1, 2], [1, 2]),
        ([1, 2], [2, 1], [0, 1]),
        ([2, 3], [1, 1], [2, 0]),
        ([3, 2], [2, 2], [2, 3]),
    ];

    for (stride, dilation, padding) in options {
        for (input, weight, groups) in [
            ([2, 4, 5, 7], [6, 2, 3, 3], 2),
            ([1, 3, 6, 5], [2, 3, 1, 1], 1),
            ([2, 2, 7, 6], [4, 1, 2, 3], 2),
        ] {
            let geometry = Geometry::new(
                &input,
                &weight,
                ConvOptions::new()
                    .with_groups(groups)
                    .with_stride(stride)
                    .with_dilation(dilation)
                    .with_padding(ConvPadding::Zeros(padding)),
            )
            .unwrap();
            let images = distinct(input.iter().product::<usize>() + 1);
            let weights = distinct(weight.iter().product::<usize>() + 1);
            let cotangents = distinct(geometry.output.iter().product::<usize>() + 1);

            for channels_last in [false, true] {
                let image = operand(&images, geometry.input, channels_last);
                let kernel = operand(&weights, geometry.weight, channels_last);
                let cotangent = operand(&cotangents, geometry.output, channels_last);

                for (kind, left, right) in [
                    (Kind::Forward, image, kernel),
                    (Kind::Input, cotangent, kernel),
                    (Kind::Weight, image, cotangent),
                ] {
                    let task = Task {
                        geometry,
                        kind,
                        left,
                        right,
                        bias: None,
                    };
                    assert_run_panels(task, true);
                    assert_run_panels(task, false);
                }
            }
        }
    }
}
