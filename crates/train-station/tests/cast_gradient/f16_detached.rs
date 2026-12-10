//! A cast from an F16 source to Bool or an integer is not differentiable: it records no edge, a
//! backward pass from it is refused, the source's gradient stays unpublished, and a conversion
//! the mode rejects fails when evaluated without publishing anything or disturbing the source.
use train_station::{BOOL_DTYPE, CastMode, ErrorKind, F16, F16_DTYPE, F32_DTYPE, Tensor};

use super::MODES;
use super::detached::{DETACHED, convert, refusal};
use super::f16_source::{gradient, leaf, seeded};
use super::half::BINARY16;

const ONE: u16 = 0x3c00;
const TWO: u16 = 0x4000;
const HALF: u16 = 0x3800;
const ONE_PLUS_ULP: u16 = 0x3c01;
const INFINITY: u16 = 0x7c00;
const NAN: u16 = 0x7e00;

#[test]
fn a_bool_or_integer_result_has_no_edge_and_refuses_backward() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for mode in MODES {
            let base = leaf(&[ONE], &[]);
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

#[test]
fn a_float_computed_from_an_integer_result_has_no_path_to_the_source() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        let base = leaf(&[ONE], &[]);
        let back = convert(&base, dtype, CastMode::Saturate)
            .cast(&F16_DTYPE)
            .unwrap();
        let values: Vec<u16> = back
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect();
        assert_eq!(values, [ONE], "{name}");
        assert_eq!(refusal(&back), ErrorKind::Gradient, "{name}");
        assert!(base.grad().is_none(), "{name}");
    }
}

#[test]
fn a_rejected_conversion_fails_on_evaluation_and_leaves_the_source_untouched() {
    let rejects: [([u16; 3], CastMode); 6] = [
        ([TWO, HALF, ONE], CastMode::Exact),
        ([TWO, INFINITY, ONE], CastMode::Exact),
        ([TWO, ONE_PLUS_ULP, ONE], CastMode::Exact),
        ([TWO, NAN, ONE], CastMode::Exact),
        ([TWO, NAN, ONE], CastMode::Truncate),
        ([TWO, INFINITY, ONE], CastMode::Truncate),
    ];
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for (patterns, mode) in rejects {
            // Bool accepts every Truncate input (it tests for nonzero), so only Exact rejects.
            if dtype.identity() == BOOL_DTYPE.identity() && mode == CastMode::Truncate {
                continue;
            }

            let base = leaf(&patterns, &[3]);
            let output = convert(&base, dtype, mode);
            let Err(error) = output.eval() else {
                panic!("{name} {mode:?} {patterns:?} must be rejected");
            };

            assert_eq!(error.kind(), ErrorKind::Execution, "{name} {mode:?}");
            let kept: Vec<u16> = base
                .to_vec::<F16>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect();
            assert_eq!(kept, patterns, "{name} {mode:?}");
            assert!(base.grad().is_none(), "{name}");

            // The source still carries its gradient identity: a float cast from it works, and
            // the published gradient is an F16 gradient of the source's shape.
            let narrow = base.cast(&F32_DTYPE).unwrap();
            seeded(&narrow, Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap());
            assert_eq!(gradient(&base).len(), 3, "{name}");
        }
    }
}

/// The patterns used above mean what their names say (independent decode of the fields).
#[test]
fn the_rejection_patterns_decode_to_their_named_values() {
    assert_eq!(BINARY16.decode(ONE), 1.0);
    assert_eq!(BINARY16.decode(TWO), 2.0);
    assert_eq!(BINARY16.decode(HALF), 0.5);
    assert_eq!(BINARY16.decode(ONE_PLUS_ULP), 1.0 + 2f32.powi(-10));
    assert_eq!(BINARY16.decode(INFINITY), f32::INFINITY);
    assert!(BINARY16.decode(NAN).is_nan());
}
