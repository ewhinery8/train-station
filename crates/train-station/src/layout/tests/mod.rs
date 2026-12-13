use super::Layout;
use crate::ErrorKind;

#[test]
fn scalar_numel_is_one() {
    assert_eq!(Layout::scalar(4).expect("F32 scalar").numel(), 1);
    assert_eq!(Layout::scalar(0).unwrap_err().kind(), ErrorKind::Layout);
    assert_eq!(
        Layout::from_shape(&[2], 0).unwrap_err().kind(),
        ErrorKind::Layout
    );
}

#[test]
fn matrix_f32_address_span() {
    let layout = Layout::from_shape(&[2, 3], 4).expect("valid F32 layout");
    assert_eq!(layout.address_span(), Some((0, 24)));
    assert!(layout.is_contiguous());
    assert_eq!(layout.numel(), 6);
}

#[test]
fn empty_address_span_is_none() {
    let layout = Layout::from_shape(&[0, 3], 4).expect("valid empty layout");
    assert_eq!(layout.address_span(), None);
    assert!(layout.is_contiguous());
}

#[test]
fn empty_extents_do_not_require_addressable_row_major_strides() {
    let huge = 1usize << 33;
    for shape in [[0, huge, huge], [huge, huge, 0], [usize::MAX, 0, 3]] {
        for element_stride in [1, 2, 4, 8, 16] {
            let layout = Layout::from_shape(&shape, element_stride).unwrap();
            assert_eq!(layout.shape(), shape);
            assert_eq!(layout.numel(), 0);
            assert_eq!(layout.address_span(), None);
            assert!(layout.is_contiguous());
        }
    }
}

#[test]
fn huge_shape_overflows() {
    let error = Layout::from_shape(&[usize::MAX, 2], 4).expect_err("product overflows");
    assert_eq!(error.kind(), ErrorKind::Layout);
}

#[test]
fn from_shape_rank_zero_equals_scalar() {
    let from_shape = Layout::from_shape(&[], 4).expect("scalar shape");
    assert_eq!(from_shape, Layout::scalar(4).expect("F32 scalar"));
}

#[test]
fn logical_walk_never_advances_outside_reachable_starts() {
    use super::visit_logical_offsets;

    // A singleton axis contributes no displacement, regardless of its stride.
    let singleton = Layout::with_offset_strides(&[2, 1], 4, &[-4, isize::MAX], 4).unwrap();
    let mut offsets = Vec::new();
    visit_logical_offsets(&singleton, |offset| offsets.push(offset));
    assert_eq!(offsets, [4, 0]);

    let reversed = Layout::with_offset_strides(&[2, 3], 20, &[-12, -4], 4).unwrap();
    offsets.clear();
    visit_logical_offsets(&reversed, |offset| offsets.push(offset));
    assert_eq!(offsets, [20, 16, 12, 8, 4, 0]);

    let extreme =
        Layout::with_offset_strides(&[2], isize::MAX as usize + 1, &[isize::MIN], 4).unwrap();
    offsets.clear();
    visit_logical_offsets(&extreme, |offset| offsets.push(offset));
    assert_eq!(offsets, [isize::MAX as usize + 1, 0]);

    assert!(Layout::with_offset_strides(&[2], 0, &[-4], 4).is_err());
    assert!(Layout::with_offset_strides(&[2], usize::MAX - 4, &[4], 4).is_err());
}

#[test]
fn empty_slice_does_not_calculate_an_element_offset() {
    use super::SliceRange;

    let empty = Layout::with_offset_strides(&[0, 2], usize::MAX, &[0, 4], 4).unwrap();
    let sliced = empty.slice(1, SliceRange::new(1, 2)).unwrap();
    assert_eq!(sliced.address_span(), None);
    assert_eq!(sliced.byte_offset(), empty.byte_offset());

    let reversed = Layout::with_offset_strides(&[2], 4, &[-4], 4).unwrap();
    assert!(reversed.slice(0, SliceRange::new(2, 2)).unwrap().is_empty());
}

#[test]
fn required_capacity_includes_the_view_offset() {
    let offset = Layout::with_offset_strides(&[2], 4, &[4], 4).unwrap();
    assert_eq!(offset.checkout_bytes(4), 12);
}

#[test]
fn exhaustive_small_signed_layouts_match_coordinate_reference() {
    use super::{LogicalCopy, copy_logical, visit_logical_offsets};

    let stride_choices = [-16isize, -8, -4, 0, 4, 8, 16];
    let source: Vec<u32> = (0..128).collect();
    let mut cases = 0;

    for rank in 0..=3u32 {
        for shape_code in 0..4usize.pow(rank) {
            let shape: Vec<_> = (0..rank)
                .map(|axis| (shape_code / 4usize.pow(axis)) % 4)
                .collect();
            for stride_code in 0..7usize.pow(rank) {
                let strides: Vec<_> = (0..rank)
                    .map(|axis| stride_choices[(stride_code / 7usize.pow(axis)) % 7])
                    .collect();
                let layout = Layout::with_offset_strides(&shape, 128, &strides, 4).unwrap();
                let count: usize = shape.iter().product();

                // Independent coordinate reconstruction, not the production carry walker.
                let expected: Vec<_> = (0..count)
                    .map(|mut linear| {
                        let mut offset = 128i128;
                        for (&size, &stride) in shape.iter().zip(&strides).rev() {
                            offset += (linear % size) as i128 * stride as i128;
                            linear /= size;
                        }
                        usize::try_from(offset).unwrap()
                    })
                    .collect();

                let mut visited = Vec::new();
                visit_logical_offsets(&layout, |offset| visited.push(offset));
                assert_eq!(visited, expected);

                let span = expected
                    .iter()
                    .min()
                    .zip(expected.iter().max())
                    .map(|(&start, &end)| (start, end + 4));
                assert_eq!(layout.address_span(), span);
                assert_eq!(
                    layout.is_contiguous(),
                    expected
                        .iter()
                        .enumerate()
                        .all(|(index, &offset)| offset == 128 + 4 * index)
                );

                let mut destination = vec![u32::MAX; count * 2];
                // SAFETY: bounded, four-byte-aligned offsets index initialized source
                // u32s. Disjoint destination has room for count writes with 8-byte stride.
                unsafe {
                    copy_logical(
                        LogicalCopy {
                            source: source.as_ptr().cast(),
                            destination: destination.as_mut_ptr().cast(),
                            width: 4,
                        },
                        &layout,
                        8,
                    );
                }

                for (index, &offset) in expected.iter().enumerate() {
                    assert_eq!(destination[2 * index], source[offset / 4]);
                    assert_eq!(destination[2 * index + 1], u32::MAX);
                }

                let mut packed = vec![u32::MAX; count + 1];
                // SAFETY: the same validated source span and a disjoint packed
                // destination with one untouched guard element after its tail.
                unsafe {
                    copy_logical(
                        LogicalCopy {
                            source: source.as_ptr().cast(),
                            destination: packed.as_mut_ptr().cast(),
                            width: 4,
                        },
                        &layout,
                        4,
                    );
                }

                for (index, &offset) in expected.iter().enumerate() {
                    assert_eq!(packed[index], source[offset / 4]);
                }
                assert_eq!(packed[count], u32::MAX);

                cases += 1;
            }
        }
    }
    assert_eq!(cases, 22_765);
}

#[test]
fn logical_copy_preserves_encoding_and_destination_padding() {
    use super::{LogicalCopy, copy_logical};

    let source = [1u8, 2, 90, 91, 3, 4, 92, 93];
    for (element_stride, destination_stride, width) in [(4, 2, 2), (2, 4, 2), (4, 4, 2)] {
        let layout = Layout::from_shape(&[2], element_stride).unwrap();
        let mut destination = [255u8; 9];

        // SAFETY: both two-element encoded spans fit their disjoint arrays;
        // only width initialized source bytes are copied into exclusive slots.
        unsafe {
            copy_logical(
                LogicalCopy {
                    source: source.as_ptr(),
                    destination: destination.as_mut_ptr(),
                    width,
                },
                &layout,
                destination_stride,
            );
        }

        for (index, &byte) in destination.iter().enumerate() {
            let element = index / destination_stride;
            let lane = index % destination_stride;
            let expected = if element < 2 && lane < width {
                source[element * element_stride + lane]
            } else {
                255
            };
            assert_eq!(byte, expected);
        }
    }
}

#[test]
fn point_and_rebased_equal_the_checked_constructors() {
    assert_eq!(
        Layout::point(12, 4),
        Layout::with_offset_strides(&[], 12, &[], 4).unwrap()
    );

    let slab = Layout::with_offset_strides(&[2, 3], 24, &[-12, 4], 4).unwrap();
    for offset in [12usize, 16, 24, 40] {
        let rebuilt =
            Layout::with_offset_strides(slab.shape(), offset, slab.byte_strides(), 4).unwrap();
        assert_eq!(slab.rebased(offset), rebuilt);
        assert_eq!(slab.rebased(offset).address_span(), rebuilt.address_span());
    }

    let empty = Layout::with_offset_strides(&[0, 3], 8, &[12, 4], 4).unwrap();
    let moved = empty.rebased(20);
    assert_eq!(moved.byte_offset(), 20);
    assert_eq!(moved.address_span(), None);
    assert!(moved.is_contiguous());
}

fn cursor_layouts() -> Vec<Layout> {
    let mut layouts = vec![
        Layout::from_shape(&[2, 3, 4], 4).unwrap(),
        Layout::from_shape(&[1], 4).unwrap(),
        Layout::from_shape(&[], 4).unwrap(),
        // transposed [3, 2] of a [2, 3] buffer
        Layout::with_offset_strides(&[3, 2], 0, &[4, 12], 4).unwrap(),
        // negative strides on both axes
        Layout::with_offset_strides(&[2, 3], 20, &[-12, -4], 4).unwrap(),
        // expanded: a zero stride and a size-1 axis with a wild stride
        Layout::with_offset_strides(&[3, 1, 2], 4, &[0, isize::MAX, 4], 4).unwrap(),
        Layout::with_offset_strides(&[2, 3], 0, &[0, 0], 4).unwrap(),
        // a slice of a wider buffer: compact rows, gaps between
        Layout::with_offset_strides(&[2, 2], 8, &[20, 4], 4).unwrap(),
    ];

    // Rank 9 crosses the inline digit cap: strided via a reversed last axis.
    let shape = [2usize, 1, 2, 1, 2, 1, 2, 1, 3];
    let mut strides = [0isize; 9];
    let mut next = 4isize;

    for axis in (0..9).rev() {
        strides[axis] = next;
        next *= shape[axis] as isize;
    }

    strides[8] = -4;
    layouts.push(Layout::with_offset_strides(&shape, 8, &strides, 4).unwrap());
    layouts.push(Layout::from_shape(&shape, 4).unwrap());

    layouts
}

#[test]
fn cursor_walks_match_the_logical_offsets_in_both_directions() {
    use super::{LogicalCursor, visit_logical_offsets};

    for layout in cursor_layouts() {
        let mut expected = Vec::new();
        visit_logical_offsets(&layout, |offset| expected.push(offset));

        let numel = layout.numel();
        let mut forward = LogicalCursor::at(&layout, 0);
        let mut walked = vec![forward.offset()];

        for _ in 1..numel {
            forward.advance(&layout);
            walked.push(forward.offset());
        }

        assert_eq!(walked, expected, "forward over {layout:?}");
        assert_eq!(forward.index(), numel - 1);

        let mut backward = LogicalCursor::at(&layout, numel - 1);
        let mut reversed = vec![backward.offset()];

        for _ in 1..numel {
            backward.retreat(&layout);
            reversed.push(backward.offset());
        }

        reversed.reverse();
        assert_eq!(reversed, expected, "reverse over {layout:?}");

        for start in 0..numel {
            let mut cursor = LogicalCursor::at(&layout, start);
            assert_eq!(
                cursor.offset(),
                expected[start],
                "at({start}) over {layout:?}"
            );

            if start + 1 < numel {
                cursor.advance(&layout);
                assert_eq!(cursor.offset(), expected[start + 1]);
                cursor.retreat(&layout);
                assert_eq!(cursor.offset(), expected[start]);
                assert_eq!(cursor, LogicalCursor::at(&layout, start));
            }
        }
    }

    let empty = Layout::from_shape(&[0, 3], 4).unwrap();
    assert_eq!(empty.numel(), 0);
    assert_eq!(LogicalCursor::EMPTY.index(), 0);
}

#[test]
fn cursor_seeks_reuse_digits_and_match_fresh_cursors_and_logical_offsets() {
    use crate::layout::{LogicalCursor, visit_logical_offsets};
    use crate::tests::Arm;

    let mut layouts = cursor_layouts();
    layouts.push(Layout::with_offset_strides(&[2; 8], 4, &[0, 0, 0, 0, 0, 0, 0, -4], 4).unwrap());

    for layout in layouts {
        let mut expected = Vec::new();
        visit_logical_offsets(&layout, |offset| expected.push(offset));
        let mut cursor = LogicalCursor::at(&layout, 0);

        // Reverse visits force carries and borrows after seeks. The fresh constructor is
        // the simple direct-seek control; the offset walker is an independent oracle.
        for index in (0..layout.numel()).rev() {
            let direct_probe = Arm::new();
            let fresh = LogicalCursor::at(&layout, index);
            let direct_allocations = direct_probe.hits();
            drop(direct_probe);

            if layout.rank() > 8 && !layout.is_contiguous() {
                assert!(
                    direct_allocations > 0,
                    "direct-seek control did not allocate"
                );
            }

            let probe = Arm::new();
            cursor.seek(&layout, index);
            assert_eq!(probe.hits(), 0, "seek allocated at rank {}", layout.rank());
            drop(probe);

            assert_eq!(cursor, fresh);
            assert_eq!(cursor.offset(), expected[index]);

            if index + 1 < layout.numel() {
                cursor.advance(&layout);
                assert_eq!(cursor.offset(), expected[index + 1]);
                cursor.retreat(&layout);
                assert_eq!(cursor, fresh);
            }
        }
    }
}
