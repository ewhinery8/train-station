//! The BF16-source forward matrix over every source layout, and the failure state of a rejected
//! conversion: nothing is published, the lowest failing logical index is named for packed and
//! strided sources alike, and the source is left untouched.
use train_station::{CastMode, CastOptions, ErrorKind, I8_DTYPE, SliceRange, U8_DTYPE};

use super::{MODES, Route, boundary, check, read_bits, rejection, targets, tensor};
use crate::oracle;

/// `check` for every target and mode.
fn check_all(source: &train_station::Tensor, logical: &[u16]) {
    for target in targets() {
        for mode in MODES {
            check(source, logical, Route { target, mode });
        }
    }
}

#[test]
fn a_scalar_source_converts_every_boundary_value() {
    for bits in boundary() {
        check_all(&tensor(&[bits], &[]), &[bits]);
    }
}

#[test]
fn an_empty_source_converts_to_an_empty_result_of_the_same_shape() {
    for shape in [&[0usize][..], &[3, 0], &[0, 2, 0]] {
        check_all(&tensor(&[], shape), &[]);
    }
}

#[test]
fn a_rank_five_source_converts_in_row_major_order() {
    let vector = boundary();
    let logical: Vec<u16> = vector.iter().copied().cycle().take(72).collect();
    check_all(&tensor(&logical, &[2, 3, 2, 2, 3]), &logical);
}

#[test]
fn an_offset_source_converts_its_window() {
    let vector = boundary();
    let base = tensor(&vector, &[vector.len()]);
    let window = 5..(vector.len() - 4);
    let view = base
        .slice(0, SliceRange::new(window.start, window.end))
        .unwrap();

    assert_eq!(read_bits(&view), vector[window.clone()]);
    check_all(&view, &vector[window]);
}

#[test]
fn an_expanded_source_converts_each_broadcast_lane() {
    let column = [0x3fc0, 0xffc1, 0x7f7f];
    let view = tensor(&column, &[3, 1]).expand(&[3, 4]).unwrap();
    let logical: Vec<u16> = column.iter().flat_map(|&bits| [bits; 4]).collect();

    assert_eq!(read_bits(&view), logical);
    check_all(&view, &logical);
}

#[test]
fn a_transposed_source_converts_in_logical_order() {
    let base_bits = [0x3f80, 0x3fc0, 0xff80, 0x0001, 0x7fc0, 0x5f00];
    let view = tensor(&base_bits, &[2, 3]).transpose(0, 1).unwrap();
    // The view is [3, 2]: logical lane (row, column) is the base lane (column, row).
    let logical: Vec<u16> = (0..6)
        .map(|lane| base_bits[(lane % 2) * 3 + lane / 2])
        .collect();

    assert_eq!(read_bits(&view), logical);
    check_all(&view, &logical);
}

#[test]
fn a_rejection_names_the_lowest_logical_index_of_a_strided_source() {
    // Base lanes 1 and 3 are not integers; in the transposed [3, 2] view they sit at logical
    // lanes 2 and 1, so the lowest failing logical index (1) comes from the later storage lane (3).
    let one = oracle::exact(1.0);
    let half = oracle::exact(0.5);
    let base_bits = [one, half, one, half, one, one];
    let view = tensor(&base_bits, &[2, 3]).transpose(0, 1).unwrap();
    let logical = read_bits(&view);
    let first = logical.iter().position(|&bits| bits == half).unwrap();
    assert_eq!(first, 1);

    for dtype in [&I8_DTYPE, &U8_DTYPE] {
        let output = view.cast(dtype).unwrap();
        let error = rejection(&output, "a fraction is not an exact integer");
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(error.to_string().contains("index 1"), "{error}");
    }
}

#[test]
fn a_rejected_conversion_publishes_nothing_and_leaves_the_source_untouched() {
    let vector = boundary();
    let source = tensor(&vector, &[vector.len()]);
    let before = read_bits(&source);

    for dtype in [&I8_DTYPE, &U8_DTYPE] {
        for mode in [CastMode::Exact, CastMode::Truncate] {
            let output = source.cast_with(dtype, CastOptions { mode }).unwrap();
            assert!(output.eval().is_err(), "{} {mode:?}", dtype.identity().name);
            assert!(output.eval().is_err(), "a second evaluation also fails");
            assert_eq!(read_bits(&source), before);
        }

        // The same source still converts where the mode accepts every lane.
        let saturated = source
            .cast_with(
                dtype,
                CastOptions {
                    mode: CastMode::Saturate,
                },
            )
            .unwrap();
        assert_eq!(saturated.shape(), source.shape());
        assert!(saturated.eval().is_ok());
    }
}
