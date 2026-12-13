//! A cast from a C128 source to Bool or an integer is not differentiable: it records no edge, a
//! backward pass from it is refused, the source's gradient stays unpublished (or unchanged when
//! one was already published), and a conversion the mode rejects fails when evaluated without
//! publishing anything or disturbing the source. Only Bool reads the imaginary part, so an
//! integer target accepts a NaN, infinite or huge imaginary part that Bool rejects, and a tiny
//! F64 imaginary part that F32 would flush to zero still makes Bool see a nonzero value.
use train_station::{BOOL_DTYPE, C64, C64_DTYPE, C128, CastMode, ErrorKind, Tensor};

use super::MODES;
use super::c128_source::{components, gradient, leaf, seeded};
use super::detached::{DETACHED, convert, refusal};

#[test]
fn a_bool_or_integer_result_has_no_edge_and_refuses_backward() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for mode in MODES {
            let base = leaf(&[C128::new(1.0, 0.0)], &[]);
            let output = convert(&base, dtype, mode);
            assert_eq!(output.dtype().identity(), dtype.identity());
            // A node cannot drop its history, so this succeeds only for a result with no edge.
            assert!(
                output.clone().requires_grad(false).is_ok(),
                "{name} {mode:?} recorded a gradient edge"
            );
            assert_eq!(refusal(&output), ErrorKind::Gradient, "{name} {mode:?}");
            assert!(base.grad().is_none(), "{name} {mode:?}");
        }
    }
}

/// An imaginary part Bool would reject changes nothing for an integer target: the conversion
/// still succeeds and is still detached.
#[test]
fn an_integer_target_ignores_an_imaginary_part_and_stays_detached() {
    for dtype in DETACHED {
        if dtype.identity() == BOOL_DTYPE.identity() {
            continue;
        }
        let name = dtype.identity().name;
        for imaginary in [f64::NAN, f64::INFINITY, -0.0, 7.5, f64::MAX, 1e-300] {
            let base = leaf(&[C128::new(1.0, imaginary)], &[]);
            let output = convert(&base, dtype, CastMode::Exact);
            output.eval().unwrap();
            assert_eq!(refusal(&output), ErrorKind::Gradient, "{name} {imaginary}");
            assert!(base.grad().is_none(), "{name} {imaginary}");
        }
    }
}

#[test]
fn a_complex_computed_from_an_integer_result_has_no_path_to_the_source() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        let base = leaf(&[C128::new(1.0, 0.0)], &[]);
        let back = convert(&base, dtype, CastMode::Saturate)
            .cast(&C64_DTYPE)
            .unwrap();
        assert_eq!(components(&base), [[1.0f64.to_bits(), 0]], "{name}");
        assert_eq!(refusal(&back), ErrorKind::Gradient, "{name}");
        assert!(base.grad().is_none(), "{name}");
    }
}

/// A gradient published through a C64 cast is neither changed nor extended by a detached
/// conversion and its refused backward pass.
#[test]
fn a_detached_conversion_leaves_a_published_gradient_unchanged() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        let base = leaf(&[C128::new(2.0, 3.0), C128::new(-1.0, 0.5)], &[2]);
        let seed = Tensor::from_slice(&[C64::new(1.5, -2.0), C64::new(0.25, 4.0)]).unwrap();
        seeded(&base.cast(&C64_DTYPE).unwrap(), seed);
        let before = gradient(&base);
        assert_eq!(
            before,
            [[1.5f64, -2.0], [0.25, 4.0]].map(|pair| pair.map(f64::to_bits))
        );

        let output = convert(&base, dtype, CastMode::Saturate);
        assert_eq!(refusal(&output), ErrorKind::Gradient, "{name}");
        assert_eq!(gradient(&base), before, "{name}");
    }
}

/// One conversion of a three-lane source whose middle lane is `rejected`, and whether each kind of
/// target rejects it. Bool reads both components and, in Exact, accepts only 0 and 1 with a zero
/// imaginary part; an integer reads the real component only, and fails on a fraction or a value
/// out of range in Exact or on a NaN or infinity in Exact and Truncate.
struct Rejection {
    rejected: C128,
    mode: CastMode,
    bool_fails: bool,
    integer_fails: bool,
}

/// `fails` is `[bool_fails, integer_fails]`.
fn row(rejected: C128, mode: CastMode, fails: [bool; 2]) -> Rejection {
    Rejection {
        rejected,
        mode,
        bool_fails: fails[0],
        integer_fails: fails[1],
    }
}

#[test]
fn a_rejected_conversion_fails_on_evaluation_and_leaves_the_source_untouched() {
    let tiny = f64::from_bits(1);
    let rows = [
        row(C128::new(0.5, 0.0), CastMode::Exact, [true, true]),
        row(C128::new(f64::INFINITY, 0.0), CastMode::Exact, [true, true]),
        row(C128::new(f64::NAN, 0.0), CastMode::Exact, [true, true]),
        row(C128::new(f64::NAN, 5.0), CastMode::Exact, [true, true]),
        row(C128::new(1e300, 0.0), CastMode::Exact, [true, true]),
        row(C128::new(f64::NAN, 0.0), CastMode::Truncate, [false, true]),
        row(
            C128::new(f64::INFINITY, f64::NAN),
            CastMode::Truncate,
            [false, true],
        ),
        row(C128::new(0.0, 1.0), CastMode::Exact, [true, false]),
        row(C128::new(1.0, 1.0), CastMode::Exact, [true, false]),
        row(C128::new(0.0, f64::NAN), CastMode::Exact, [true, false]),
        row(
            C128::new(1.0, f64::INFINITY),
            CastMode::Exact,
            [true, false],
        ),
        row(C128::new(1.0, f64::MAX), CastMode::Exact, [true, false]),
        row(C128::new(1.0, tiny), CastMode::Exact, [true, false]),
        row(C128::new(1.0, 1e-300), CastMode::Exact, [true, false]),
    ];

    for dtype in DETACHED {
        let name = dtype.identity().name;
        let is_bool = dtype.identity() == BOOL_DTYPE.identity();
        for Rejection {
            rejected,
            mode,
            bool_fails,
            integer_fails,
        } in &rows
        {
            let source = [C128::new(1.0, 0.0), *rejected, C128::new(0.0, 0.0)];
            let base = leaf(&source, &[3]);
            let output = convert(&base, dtype, *mode);
            let result = output.eval();
            let fails = if is_bool { *bool_fails } else { *integer_fails };
            if !fails {
                result.unwrap_or_else(|error| panic!("{name} {mode:?} {rejected:?}: {error}"));
                continue;
            }

            let Err(error) = result else {
                panic!("{name} {mode:?} {rejected:?} must be rejected");
            };

            assert_eq!(error.kind(), ErrorKind::Execution, "{name} {mode:?}");
            let sent: Vec<[u64; 2]> = source
                .iter()
                .map(|value| [value.re.to_bits(), value.im.to_bits()])
                .collect();
            assert_eq!(components(&base), sent, "{name} {mode:?}");
            assert!(base.grad().is_none(), "{name}");

            // The source still carries its gradient identity: a C64 cast from it works, and
            // the published gradient is a C128 gradient of the source's shape.
            let narrow = base.cast(&C64_DTYPE).unwrap();
            let seed = [C64::new(1.0, 0.5), C64::new(2.0, 0.5), C64::new(3.0, 0.5)];
            seeded(&narrow, Tensor::from_slice(&seed).unwrap());
            assert_eq!(gradient(&base).len(), 3, "{name}");
        }
    }
}
