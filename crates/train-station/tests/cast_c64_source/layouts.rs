//! The C64-source forward matrix over every source layout, and the failure state of a rejected
//! conversion: nothing is published, the lowest failing logical index is named for packed and
//! strided sources alike, and the source is left untouched.
use train_station::{CastMode, CastOptions, ErrorKind, I8_DTYPE, SliceRange, U8_DTYPE};

use super::{MODES, Route, check, cross, read_lanes, rejection, targets, tensor};
use crate::oracle::{self, Lane};

/// `check` for every target and mode.
fn check_all(source: &train_station::Tensor, logical: &[Lane]) {
    for target in targets() {
        for mode in MODES {
            check(source, logical, Route { target, mode });
        }
    }
}

fn lane(re: f64, im: f64) -> Lane {
    Lane {
        re: oracle::exact(re),
        im: oracle::exact(im),
    }
}

#[test]
fn a_scalar_source_converts_every_boundary_lane() {
    for lane in cross() {
        check_all(&tensor(&[lane], &[]), &[lane]);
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
    let vector = cross();
    let logical: Vec<Lane> = vector.iter().copied().cycle().take(72).collect();
    check_all(&tensor(&logical, &[2, 3, 2, 2, 3]), &logical);
}

#[test]
fn an_offset_source_converts_its_window() {
    let vector = cross();
    let base = tensor(&vector, &[vector.len()]);
    let window = 5..(vector.len() - 4);
    let view = base
        .slice(0, SliceRange::new(window.start, window.end))
        .unwrap();

    assert_eq!(read_lanes(&view), vector[window.clone()]);
    check_all(&view, &vector[window]);
}

#[test]
fn an_expanded_source_converts_each_broadcast_lane() {
    let column = [lane(1.5, -0.0), lane(-2.0, 1.0), lane(65520.0, 0.5)];
    let view = tensor(&column, &[3, 1]).expand(&[3, 4]).unwrap();
    let logical: Vec<Lane> = column.iter().flat_map(|&lane| [lane; 4]).collect();

    assert_eq!(read_lanes(&view), logical);
    check_all(&view, &logical);
}

#[test]
fn a_transposed_source_converts_in_logical_order() {
    let base = [
        lane(1.0, 0.0),
        lane(1.5, 2.0),
        lane(-1.0, -0.0),
        lane(0.0, 1.0),
        lane(65504.0, 3.0),
        lane(2.0, -2.0),
    ];

    let view = tensor(&base, &[2, 3]).transpose(0, 1).unwrap();
    // The view is [3, 2]: logical lane (row, column) is the base lane (column, row).
    let logical: Vec<Lane> = (0..6)
        .map(|index| base[(index % 2) * 3 + index / 2])
        .collect();

    assert_eq!(read_lanes(&view), logical);
    check_all(&view, &logical);
}

#[test]
fn a_rejection_names_the_lowest_logical_index_of_a_strided_source() {
    // Base lanes 1 and 3 hold a fraction; in the transposed [3, 2] view they sit at logical
    // lanes 2 and 1, so the lowest failing logical index (1) comes from the later storage lane (3).
    let whole = lane(1.0, 7.0);
    let fraction = lane(0.5, 0.0);
    let base = [whole, fraction, whole, fraction, whole, whole];
    let view = tensor(&base, &[2, 3]).transpose(0, 1).unwrap();
    let logical = read_lanes(&view);
    assert_eq!(logical.iter().position(|&lane| lane == fraction), Some(1));

    for dtype in [&I8_DTYPE, &U8_DTYPE] {
        let output = view.cast(dtype).unwrap();
        let error = rejection(&output, "a fraction is not an exact integer");
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(error.to_string().contains("index 1"), "{error}");
    }

    // Bool refuses a nonzero imaginary part under Exact: base lanes 2 and 4 carry one, which
    // sit at logical lanes 4 and 3 of the transposed view, so the lowest failing one is 3.
    let flagged = [
        lane(1.0, 0.0),
        lane(0.0, 0.0),
        lane(1.0, 1.0),
        lane(0.0, 0.0),
        lane(1.0, 2.0),
        lane(1.0, 0.0),
    ];
    let view = tensor(&flagged, &[2, 3]).transpose(0, 1).unwrap();
    let output = view.cast(&train_station::BOOL_DTYPE).unwrap();
    let error = rejection(&output, "an imaginary part is not an exact Bool");
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert!(error.to_string().contains("index 3"), "{error}");
}

#[test]
fn a_rejected_conversion_publishes_nothing_and_leaves_the_source_untouched() {
    let vector = cross();
    let source = tensor(&vector, &[vector.len()]);
    let before = read_lanes(&source);

    for dtype in [&I8_DTYPE, &U8_DTYPE, &train_station::BOOL_DTYPE] {
        for mode in [CastMode::Exact, CastMode::Truncate] {
            let output = source.cast_with(dtype, CastOptions { mode }).unwrap();
            if dtype.identity().name == "bool" && mode == CastMode::Truncate {
                // Truncate never refuses a Bool lane.
                assert!(output.eval().is_ok());
                continue;
            }

            assert!(output.eval().is_err(), "{} {mode:?}", dtype.identity().name);
            assert!(output.eval().is_err(), "a second evaluation also fails");
            assert_eq!(read_lanes(&source), before);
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
