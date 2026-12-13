//! A cast from an F64 source to Bool or an integer is not differentiable: it records no edge, a
//! backward pass from it is refused, the source's gradient stays unpublished, and a conversion
//! the mode rejects fails when evaluated without publishing anything or disturbing the source.
use train_station::{BOOL_DTYPE, CastMode, ErrorKind, F32_DTYPE, F64_DTYPE, Tensor};

use super::MODES;
use super::detached::{DETACHED, convert, refusal};
use super::f64_source::{gradient, leaf, seeded};

#[test]
fn a_bool_or_integer_result_has_no_edge_and_refuses_backward() {
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for mode in MODES {
            let base = leaf(&[1.0], &[]);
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
        let base = leaf(&[1.0], &[]);
        let back = convert(&base, dtype, CastMode::Saturate)
            .cast(&F64_DTYPE)
            .unwrap();
        assert_eq!(back.to_vec::<f64>().unwrap(), [1.0], "{name}");
        assert_eq!(refusal(&back), ErrorKind::Gradient, "{name}");
        assert!(base.grad().is_none(), "{name}");
    }
}

#[test]
fn a_rejected_conversion_fails_on_evaluation_and_leaves_the_source_untouched() {
    let rejects: [(&[f64], CastMode); 5] = [
        (&[2.0, 0.5, 1.0], CastMode::Exact),
        (&[2.0, 1e300, 1.0], CastMode::Exact),
        (&[2.0, 1.0 + 2f64.powi(-40), 1.0], CastMode::Exact),
        (&[2.0, f64::NAN, 1.0], CastMode::Truncate),
        (&[2.0, f64::INFINITY, 1.0], CastMode::Truncate),
    ];
    for dtype in DETACHED {
        let name = dtype.identity().name;
        for (values, mode) in rejects {
            // Bool accepts every Truncate input (it tests for nonzero), so only Exact rejects.
            if dtype.identity() == BOOL_DTYPE.identity() && mode == CastMode::Truncate {
                continue;
            }

            let base = leaf(values, &[3]);
            let output = convert(&base, dtype, mode);
            let Err(error) = output.eval() else {
                panic!("{name} {mode:?} {values:?} must be rejected");
            };

            assert_eq!(error.kind(), ErrorKind::Execution, "{name} {mode:?}");
            let kept: Vec<u64> = base
                .to_vec::<f64>()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .collect();
            let sent: Vec<u64> = values.iter().map(|value| value.to_bits()).collect();
            assert_eq!(kept, sent, "{name} {mode:?}");
            assert!(base.grad().is_none(), "{name}");

            // The source still carries its gradient identity: a float cast from it works.
            let narrow = base.cast(&F32_DTYPE).unwrap();
            seeded(&narrow, Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap());
            assert_eq!(gradient(&base).len(), 3, "{name}");
        }
    }
}
