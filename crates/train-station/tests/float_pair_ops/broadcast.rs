//! A result of rank nine, the empty shapes, and the refused broadcast and dtype against LibTorch.
use train_station::{ErrorKind, Tensor};

use super::{Check, LEFT_SHAPE, RESULT_SHAPE, RIGHT_SHAPE, backward, cases, grad, tensor, tracked};

/// A result of rank nine reduces both slots over their broadcast axes: the value and the
/// gradient shapes match LibTorch, and the sums agree to a relative 1e-5 (the reduction order
/// differs).
#[test]
fn rank_nine_broadcast_reduces_both_seeded_slots() {
    let left: Vec<f32> = (0..12).map(|index| -1.5 + 0.5 * index as f32).collect();
    let right: Vec<f32> = (0..12).map(|index| [2.0, -1.0, 0.5][index % 3]).collect();
    let seed: Vec<f32> = (0..72)
        .map(|index| {
            let sign = if index % 2 == 1 { -1.0 } else { 1.0 };
            sign * (0.25 + 0.125 * (index % 7) as f32)
        })
        .collect();

    for case in cases() {
        let a = tracked(&left, &LEFT_SHAPE);
        let b = tracked(&right, &RIGHT_SHAPE);
        let output = (case.apply)(&a, &b).unwrap();
        assert_eq!(output.shape(), RESULT_SHAPE, "{}", case.name);

        Check {
            label: &format!("{} value", case.name),
            ulps: case.ulps,
        }
        .agrees(&output.to_vec::<f32>().unwrap(), case.rank_nine[0]);

        backward(&output, &seed);
        assert_eq!(a.grad().unwrap().shape(), LEFT_SHAPE);
        assert_eq!(b.grad().unwrap().shape(), RIGHT_SHAPE);

        for (label, actual, wanted) in [
            ("left gradient", grad(&a), case.rank_nine[1]),
            ("right gradient", grad(&b), case.rank_nine[2]),
        ] {
            for (index, (&got, &word)) in actual.iter().zip(wanted).enumerate() {
                let reference = f32::from_bits(word);
                assert!(
                    (got - reference).abs() <= 1.0e-5 * reference.abs().max(1.0e-3),
                    "{} {label}[{index}]: {got} vs LibTorch {reference}",
                    case.name
                );
            }
        }
    }
}

/// The empty shapes LibTorch broadcasts: results and gradients keep the operand shapes and a
/// reduction over an empty broadcast is a zero.
#[test]
fn empty_shapes_broadcast_with_zero_reductions() {
    let shapes: [(&[usize], &[usize], &[usize]); 6] = [
        (&[0], &[0], &[0]),
        (&[0], &[1], &[0]),
        (&[1], &[0], &[0]),
        (&[2, 0], &[1], &[2, 0]),
        (&[2, 0, 3], &[2, 1, 3], &[2, 0, 3]),
        (&[3, 1], &[1, 0], &[3, 0]),
    ];
    for case in cases() {
        for (left, right, result) in shapes {
            let count = |shape: &[usize]| shape.iter().product::<usize>();
            let a = tracked(&vec![1.0; count(left)], left);
            let b = tracked(&vec![2.0; count(right)], right);

            let output = (case.apply)(&a, &b).unwrap();
            let pair = format!("{} {left:?}, {right:?}", case.name);
            assert_eq!(output.shape(), result, "{pair}");
            assert_eq!(output.to_vec::<f32>().unwrap().len(), 0);

            output.sum().unwrap().backward().unwrap();
            assert_eq!(a.grad().unwrap().shape(), left, "{pair}: left");
            assert_eq!(b.grad().unwrap().shape(), right, "{pair}: right");
            assert!(grad(&a).iter().all(|&value| value.to_bits() == 0), "{pair}");
            assert!(grad(&b).iter().all(|&value| value.to_bits() == 0), "{pair}");
        }
    }
}

/// Invalid broadcasts are refused. Real pairs promote wider and integer operands;
/// only logaddexp accepts complex inputs.
#[test]
fn invalid_broadcasts_and_other_dtypes_are_refused() {
    let pairs: [(&[usize], &[usize]); 3] = [(&[2], &[3]), (&[2, 3], &[3, 2]), (&[0], &[2])];
    let wide = Tensor::from_slice(&[1.0_f64, 2.0]).unwrap();
    let narrow = Tensor::from_slice(&[1.0_f32, 2.0]).unwrap();
    let integer = Tensor::from_slice(&[1_i64, 2]).unwrap();
    let complex = Tensor::from_slice(&[train_station::C64::new(1.0, 0.0); 2]).unwrap();

    for case in cases() {
        for (left, right) in pairs {
            let count = |shape: &[usize]| shape.iter().product::<usize>();
            let a = tensor(&vec![2.0; count(left)], left);
            let b = tensor(&vec![2.0; count(right)], right);
            assert_eq!(
                (case.apply)(&a, &b).expect_err("pair").kind(),
                ErrorKind::Shape,
                "{} {left:?}, {right:?}",
                case.name
            );
        }

        for (a, b) in [
            (&wide, &wide),
            (&narrow, &wide),
            (&wide, &narrow),
            (&integer, &integer),
            (&narrow, &integer),
        ] {
            let output = (case.apply)(a, b).expect("real pair promotion");
            let expected = if a.dtype() == wide.dtype() || b.dtype() == wide.dtype() {
                wide.dtype()
            } else if matches!(case.name, "maximum" | "minimum")
                && a.dtype() == integer.dtype()
                && b.dtype() == integer.dtype()
            {
                integer.dtype()
            } else {
                narrow.dtype()
            };

            assert_eq!(
                output.dtype().identity(),
                expected.identity(),
                "{}",
                case.name
            );
            assert_eq!(output.shape(), [2], "{}", case.name);

            if matches!(case.name, "maximum" | "minimum") {
                if expected == wide.dtype() {
                    assert_eq!(output.to_vec::<f64>().unwrap(), [1.0, 2.0]);
                } else if expected == integer.dtype() {
                    assert_eq!(output.to_vec::<i64>().unwrap(), [1, 2]);
                } else {
                    assert_eq!(output.to_vec::<f32>().unwrap(), [1.0, 2.0]);
                }
            }
        }

        if case.name == "logaddexp" {
            let output = (case.apply)(&complex, &complex).unwrap();
            assert_eq!(output.dtype(), complex.dtype());
            assert_eq!(output.shape(), [2]);
            let values = output.to_vec::<train_station::C64>().unwrap();
            let real: Vec<_> = values.iter().map(|value| value.re).collect();
            Check {
                label: "complex logaddexp real",
                ulps: case.ulps,
            }
            .agrees(
                &real,
                &[((1.0f64 + std::f64::consts::LN_2) as f32).to_bits(); 2],
            );
            assert!(values.iter().all(|value| value.im.to_bits() == 0));
        } else {
            assert_eq!(
                (case.apply)(&complex, &complex)
                    .expect_err("complex dtype")
                    .kind(),
                ErrorKind::Dtype,
                "{}",
                case.name
            );
        }

        assert_eq!((case.apply)(&narrow, &narrow).unwrap().shape(), [2]);
    }
}
