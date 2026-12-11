//! Independent byte and coordinate references for tiles, tails and ranked placement.

use crate::dtype::Element;
use crate::kernel::{IsaLane, partition_contiguous};
use crate::layout::Layout;
use crate::ops::shared::copy_tiles::{
    CopyPointers, copy_logical_range, copy_range, copy_row_range,
};
use crate::ops::shared::tests::test_support::forced;
use crate::ops::shared::tests::test_support::team_limit;
use crate::{CpuFeatures, SliceRange, Tensor};

fn available_isas() -> Vec<IsaLane> {
    let mut isas = vec![IsaLane::Scalar];
    if cfg!(target_arch = "x86_64") {
        let features = CpuFeatures::detect();
        if features.sse2() {
            isas.push(IsaLane::Sse);
        }
        if features.avx2() {
            isas.push(IsaLane::Avx2);
        }
    }

    isas
}

#[test]
fn every_element_width_preserves_unaligned_bytes_across_tiles_and_rank_cuts() {
    for width in [1usize, 2, 4, 8, 16] {
        for (rows, columns) in [
            (0usize, 17usize),
            (1, 17),
            (3, 15),
            (4, 16),
            (5, 17),
            (19, 37),
        ] {
            let column_pitch = rows * width + 13;
            let matrix_step = columns * column_pitch + 31;
            let source: Vec<u8> = (0usize..2 * matrix_step + 32)
                .map(|index| (index.wrapping_mul(137) ^ (index >> 3)) as u8)
                .collect();

            for (row_step, column_step) in [
                (width as isize, column_pitch as isize),
                (-(width as isize), column_pitch as isize),
                (0, column_pitch as isize),
                (width as isize, -(column_pitch as isize)),
            ] {
                let row_offset = if row_step < 0 {
                    rows.saturating_sub(1) * width
                } else {
                    0
                };
                let offset = 3
                    + row_offset
                    + if column_step < 0 {
                        columns.saturating_sub(1) * column_pitch
                    } else {
                        0
                    };
                let layout = Layout::with_offset_strides(
                    &[2, rows, columns],
                    offset,
                    &[matrix_step as isize, row_step, column_step],
                    width,
                )
                .unwrap();
                let count = layout.numel();
                let expected: Vec<u8> = (0..count)
                    .flat_map(|index| {
                        let matrix = index / (rows * columns);
                        let row = index / columns % rows;
                        let column = index % columns;
                        let from = (offset as isize
                            + matrix as isize * matrix_step as isize
                            + row as isize * row_step
                            + column as isize * column_step)
                            as usize;
                        source[from..from + width].iter().copied()
                    })
                    .collect();

                for isa in available_isas() {
                    for workers in [1, 2, 4, 7] {
                        let mut output = vec![0xa5; count * width + 2];

                        for rank in 0..workers {
                            let range = partition_contiguous(count, rank, workers);
                            // SAFETY: the independent byte fixture covers every reachable
                            // source encoding; each rank owns its packed destination range.
                            unsafe {
                                copy_range(
                                    &layout,
                                    CopyPointers {
                                        source: source.as_ptr(),
                                        output: output.as_mut_ptr().add(1),
                                        width,
                                    },
                                    range,
                                    isa,
                                );
                            }
                        }

                        assert_eq!(
                            &output[1..1 + count * width],
                            expected,
                            "width={width} shape={rows}x{columns} stride={row_step} isa={isa:?} workers={workers}"
                        );
                        assert_eq!((output[0], output[count * width + 1]), (0xa5, 0xa5));
                    }

                    if count > 2 {
                        let range = (1, count - 1);
                        let mut output = vec![0xa5; count * width + 2];

                        // SAFETY: as above; the head and tail elements are excluded.
                        unsafe {
                            copy_range(
                                &layout,
                                CopyPointers {
                                    source: source.as_ptr(),
                                    output: output.as_mut_ptr().add(1),
                                    width,
                                },
                                range,
                                isa,
                            );
                        }

                        assert_eq!(
                            &output[1 + width..1 + (count - 1) * width],
                            &expected[width..(count - 1) * width]
                        );
                        assert!(output[..1 + width].iter().all(|byte| *byte == 0xa5));
                        assert!(
                            output[1 + (count - 1) * width..]
                                .iter()
                                .all(|byte| *byte == 0xa5)
                        );
                    }
                }
            }
        }
    }
}

fn materializers_and_joins<T: Element + PartialEq + std::fmt::Debug>(values: Vec<T>) {
    let (rows, columns) = (521, 509);
    let logical: Vec<T> = (0..rows)
        .flat_map(|row| {
            let values = &values;
            (0..columns).map(move |column| values[(column + 1) * (rows + 2) + row + 1])
        })
        .collect();
    let repeated = [logical.as_slice(), logical.as_slice()].concat();
    let by_row: Vec<T> = logical
        .chunks(columns)
        .flat_map(|row| row.iter().chain(row).copied())
        .collect();
    let by_element: Vec<T> = logical.iter().flat_map(|&value| [value; 2]).collect();

    for (suffix, isa) in [
        ("", IsaLane::Scalar),
        ("_sse", IsaLane::Sse),
        ("_avx2", IsaLane::Avx2),
    ] {
        if !available_isas().contains(&isa) {
            continue;
        }

        for workers in [1, 2, 4] {
            if workers > 1 && (!cfg!(feature = "parallel") || workers > team_limit()) {
                continue;
            }

            let schedule = match workers {
                1 => "copy-tile-serial",
                2 => "copy-tile-team2",
                _ => "copy-tile-team4",
            };

            for (kernel, operation, dim, expected) in [
                (
                    match T::descriptor().identity().name {
                        "f32" => "copy_f32_cpu",
                        "f64" => "copy_f64_cpu",
                        _ => "copy_host_cpu",
                    },
                    0,
                    0,
                    logical.as_slice(),
                ),
                ("compact_cpu", 1, 0, logical.as_slice()),
                ("concatenate_cpu", 2, 0, repeated.as_slice()),
                ("concatenate_cpu", 2, 1, by_row.as_slice()),
                ("stack_cpu", 3, 0, repeated.as_slice()),
                ("stack_cpu", 3, 1, by_row.as_slice()),
                ("stack_cpu", 3, 2, by_element.as_slice()),
            ] {
                let runtime = forced(&format!("{kernel}{suffix}"), schedule, workers);
                runtime.enter(|| {
                    let stored =
                        Tensor::from_iter(values.iter().copied(), &[columns + 1, rows + 2])
                            .unwrap();
                    let view = stored
                        .slice(0, SliceRange::new(1, columns + 1))
                        .unwrap()
                        .slice(1, SliceRange::new(1, rows + 1))
                        .unwrap()
                        .transpose(0, 1)
                        .unwrap();
                    let output = match operation {
                        0 => view.contiguous().unwrap(),
                        1 => view.compact().unwrap(),
                        2 => Tensor::concatenate(&[&view, &view], dim).unwrap(),
                        _ => Tensor::stack(&[&view, &view], dim).unwrap(),
                    };

                    assert!(output.layout().is_contiguous());
                    assert_eq!(output.to_vec::<T>().unwrap(), expected);
                });

                let paths = runtime.selected_paths();
                assert_eq!(paths.len(), 1);
                assert_eq!(paths[0].name, format!("{kernel}{suffix}"));
                assert_eq!(paths[0].configuration().name(), schedule);
                assert_eq!(paths[0].workers(), workers);
            }
        }
    }
}

#[test]
fn registered_materializers_and_joins_use_each_width_isa_and_team() {
    let count = (509 + 1) * (521 + 2);
    materializers_and_joins((0..count).map(|index| index as u8).collect());
    materializers_and_joins((0..count).map(|index| index as u16).collect());
    materializers_and_joins(
        (0..count)
            .map(|index| (index as u32).wrapping_mul(0x9e37_79b9))
            .collect(),
    );
    materializers_and_joins(
        (0..count)
            .map(|index| (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect(),
    );
    materializers_and_joins(
        (0..count)
            .map(|index| u128::MAX - ((index as u128) << 87))
            .collect(),
    );
    materializers_and_joins((0..count).map(|index| index as f32).collect());
    materializers_and_joins((0..count).map(|index| index as f64).collect());
}

#[test]
fn pitched_output_tiles_preserve_other_pieces_and_unaligned_row_gaps() {
    for width in [1usize, 2, 4, 8, 16] {
        let (rows, columns) = (19usize, 37usize);
        let source: Vec<u8> = (0usize..2 * rows * columns * width + 3)
            .map(|index| (index.wrapping_mul(173) ^ (index >> 5)) as u8)
            .collect();
        let layout = Layout::with_offset_strides(
            &[2, rows, columns],
            3,
            &[
                (rows * columns * width) as isize,
                width as isize,
                (rows * width) as isize,
            ],
            width,
        )
        .unwrap();
        let pitch = (columns + 11) * width + 1;

        for isa in available_isas() {
            for workers in [1, 2, 4, 7] {
                let mut output = vec![0xa5; 2 * rows * pitch + 2];
                let mut expected = output.clone();

                for index in 1..layout.numel() - 1 {
                    let matrix = index / (rows * columns);
                    let row = index / columns % rows;
                    let column = index % columns;
                    let from = 3 + (matrix * rows * columns + column * rows + row) * width;
                    let to = 1 + (matrix * rows + row) * pitch + column * width;
                    expected[to..to + width].copy_from_slice(&source[from..from + width]);
                }

                for rank in 0..workers {
                    let (start, end) = partition_contiguous(layout.numel() - 2, rank, workers);
                    // SAFETY: full source storage and disjoint rank-owned rows;
                    // byte-misaligned row gaps and both excluded elements remain guarded.
                    unsafe {
                        copy_row_range(
                            &layout,
                            CopyPointers {
                                source: source.as_ptr(),
                                output: output.as_mut_ptr().add(1),
                                width,
                            },
                            (start + 1, end + 1),
                            (isa, pitch),
                        );
                    }
                }

                assert_eq!(
                    output, expected,
                    "width={width} isa={isa:?} workers={workers}"
                );
            }
        }
    }
}

#[test]
fn mixed_dtype_join_converts_strided_pieces_inside_each_rank() {
    let (rows, columns) = (521, 509);
    let first: Vec<f32> = (0..rows * columns).map(|index| index as f32).collect();
    let second: Vec<f64> = first.iter().map(|value| f64::from(*value) + 0.5).collect();
    let expected: Vec<f64> = (0..rows)
        .flat_map(|row| {
            let first = &first;
            let second = &second;
            (0..2 * columns).map(move |column| {
                if column < columns {
                    f64::from(first[column * rows + row])
                } else {
                    second[(column - columns) * rows + row]
                }
            })
        })
        .collect();

    for workers in [1, 2, 4] {
        if workers > 1 && (!cfg!(feature = "parallel") || workers > team_limit()) {
            continue;
        }

        let schedule = match workers {
            1 => "copy-tile-serial",
            2 => "copy-tile-team2",
            _ => "copy-tile-team4",
        };

        let runtime = forced("concatenate_cpu", schedule, workers);
        runtime.enter(|| {
            let source = Tensor::from_iter(first.iter().copied(), &[columns, rows])
                .unwrap()
                .transpose(0, 1)
                .unwrap();
            let other = Tensor::from_iter(second.iter().copied(), &[columns, rows])
                .unwrap()
                .transpose(0, 1)
                .unwrap();
            let output = Tensor::concatenate(&[&source, &other], 1).unwrap();
            assert_eq!(output.to_vec::<f64>().unwrap(), expected);
        });

        assert_eq!(runtime.selected_paths()[0].workers(), workers);
    }
}

/// Every range of a transposed, permuted, offset and reversed view copies the
/// logical elements in order, whatever the tile boundaries do.
#[test]
fn every_range_of_a_strided_view_copies_its_logical_elements() {
    let values: Vec<f32> = (0..3 * 40 * 37).map(|slot| slot as f32).collect();
    let stored = Tensor::from_iter(values.iter().copied(), &[3, 40, 37]).unwrap();
    let views = [
        stored.transpose(1, 2).unwrap(),
        stored.permute(&[1, 2, 0]).unwrap(),
        stored
            .slice(1, crate::layout::SliceRange::new(3, 35))
            .unwrap()
            .transpose(1, 2)
            .unwrap(),
    ];

    for view in views {
        let logical = view.to_vec::<f32>().unwrap();
        let layout = view.layout().clone();
        let lease = crate::execution::Value::realize(view.value()).unwrap();
        let numel = layout.numel();

        for (start, end) in [
            (0, numel),
            (1, numel - 1),
            (17, numel / 2 + 3),
            (numel / 3, numel / 3 + 1),
            (numel / 2, numel),
            (5, 11),
        ] {
            let mut out = vec![f32::NAN; numel];
            let pointers = CopyPointers {
                source: lease.as_ptr(),
                output: out.as_mut_ptr().cast(),
                width: 4,
            };

            // SAFETY: the lease covers the view's span and `out` holds every element.
            unsafe { copy_logical_range(&layout, pointers, (start, end)) };

            for (at, value) in out.iter().enumerate() {
                if (start..end).contains(&at) {
                    assert_eq!(
                        value.to_bits(),
                        logical[at].to_bits(),
                        "{at} of {start}..{end}"
                    );
                } else {
                    assert!(value.is_nan(), "{at} outside {start}..{end} was written");
                }
            }
        }
    }
}
