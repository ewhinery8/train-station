use super::{Piece, place_piece, place_stack_piece};
use crate::kernel::IsaLane;
use crate::layout::Layout;

#[test]
fn packed_stack_counts_inner_runs_for_i14() {
    let source_layout = Layout::with_offset_strides(&[2048, 256], 3, &[1024, 4], 4).unwrap();
    let destination_layout = Layout::from_shape(&[2048, 2, 256], 4).unwrap();
    let source: Vec<u8> = (0..source_layout.numel() * 4 + 3)
        .map(|at| (at % 251) as u8)
        .collect();
    let mut destination = vec![0xa5; destination_layout.numel() * 4];
    let mut incumbent = destination.clone();
    let mut runs = 0;

    for start in 0..2 {
        let piece = Piece {
            source: source.as_ptr(),
            source_layout: &source_layout,
            destination: destination.as_mut_ptr(),
            destination_layout: &destination_layout,
            dim: 1,
            start,
            width: 4,
            conversion: None,
        };

        // SAFETY: initialized offset source, fresh disjoint output, full
        // source range; each input ordinal owns distinct destination runs.
        unsafe {
            runs += place_stack_piece(piece, (0, source_layout.numel()), IsaLane::Scalar);
            place_piece(
                Piece {
                    destination: incumbent.as_mut_ptr(),
                    ..piece
                },
                (0, source_layout.numel()),
                IsaLane::Scalar,
            );
        }
    }

    assert_eq!(runs, 4096);
    assert_eq!(destination, incumbent);

    for row in 0..2048 {
        for slot in 0..2 {
            let start = (row * 2 + slot) * 1024;
            assert_eq!(
                &destination[start..start + 1024],
                &source[3 + row * 1024..3 + (row + 1) * 1024]
            );
        }
    }
}

#[test]
fn packed_stack_runs_preserve_offsets_widths_and_partial_ranges() {
    for width in [1, 2, 4, 8, 16] {
        let source_layout = Layout::with_offset_strides(
            &[2, 3, 5],
            3,
            &[(15 * width) as isize, (5 * width) as isize, width as isize],
            width,
        )
        .unwrap();
        let source: Vec<u8> = (0..30 * width + 3).map(|at| at as u8).collect();

        for dim in 0..=3 {
            let mut shape = vec![2, 3, 5];
            shape.insert(dim, 3);
            let destination_layout = Layout::from_shape(&shape, width).unwrap();
            let mut destination = vec![0xa5; 90 * width];
            let mut expected = destination.clone();
            let length = source_layout.shape()[dim..].iter().product::<usize>();

            for slot in 0..3 {
                let piece = Piece {
                    source: source.as_ptr(),
                    source_layout: &source_layout,
                    destination: destination.as_mut_ptr(),
                    destination_layout: &destination_layout,
                    dim,
                    start: slot,
                    width,
                    conversion: None,
                };

                for range in [(0, 7), (7, 23), (23, 30)] {
                    // SAFETY: ranges partition the initialized source; the
                    // Stack map gives each range and slot exclusive output.
                    unsafe { place_stack_piece(piece, range, IsaLane::Scalar) };

                    for position in range.0..range.1 {
                        let output = (position / length * 3 + slot) * length + position % length;
                        expected[output * width..(output + 1) * width].copy_from_slice(
                            &source[3 + position * width..3 + (position + 1) * width],
                        );
                    }

                    assert_eq!(destination, expected);
                }
            }
        }
    }
}

#[test]
fn stack_inner_runs_fall_back_for_signed_source_rows() {
    let source_layout = Layout::with_offset_strides(&[2, 3], 5, &[-3, -1], 1).unwrap();
    let source = [1u8, 2, 3, 4, 5, 6];

    for dim in 0..=2 {
        let mut shape = vec![2, 3];
        shape.insert(dim, 2);
        let destination_layout = Layout::from_shape(&shape, 1).unwrap();
        let mut destination = [0xa5; 12];

        for slot in 0..2 {
            let piece = Piece {
                source: source.as_ptr(),
                source_layout: &source_layout,
                destination: destination.as_mut_ptr(),
                destination_layout: &destination_layout,
                dim,
                start: slot,
                width: 1,
                conversion: None,
            };

            // SAFETY: reversed source addresses stay inside its initialized
            // bytes; each slot owns distinct fresh destination elements.
            let runs = unsafe { place_stack_piece(piece, (0, 6), IsaLane::Scalar) };
            assert_eq!(runs, 0);
        }

        let length = source_layout.shape()[dim..].iter().product::<usize>();
        for position in 0..6 {
            for slot in 0..2 {
                let output = (position / length * 2 + slot) * length + position % length;
                assert_eq!(destination[output], source[5 - position]);
            }
        }
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn stack_inner_runs_skip_empty_geometry_before_products() {
    let side = 1usize << 32;
    let source_layout = Layout::with_offset_strides(&[0, side, side], 0, &[0; 3], 4).unwrap();
    let destination_layout =
        Layout::with_offset_strides(&[0, 2, side, side], 0, &[0; 4], 4).unwrap();
    let piece = Piece {
        source: std::ptr::null(),
        source_layout: &source_layout,
        destination: std::ptr::null_mut(),
        destination_layout: &destination_layout,
        dim: 1,
        start: 0,
        width: 4,
        conversion: None,
    };

    // SAFETY: the empty range performs no pointer arithmetic or access.
    let runs = unsafe { place_stack_piece(piece, (0, 0), IsaLane::Scalar) };
    assert_eq!(runs, 0);
}
