//! Integer extremes, a result of rank nine, empty shapes and the typed shape refusal of the six
//! comparisons against the probe rows of `expected.txt`.
use train_station::kernel::DispatchMode;
use train_station::{ErrorKind, F32_DTYPE, Tensor};

use super::{OPS, render, rows, runtimes, tensor};

#[test]
fn integer_extremes_compare_exactly() {
    let extreme = rows("extreme", 2);
    let left = Tensor::from_slice(&[i64::MIN, i64::MAX, i64::MAX, -1, i64::MIN]).unwrap();
    let right =
        Tensor::from_slice(&[i64::MAX, i64::MIN, i64::MAX - 1, i64::MAX, i64::MIN]).unwrap();

    for (name, op) in OPS {
        assert_eq!(
            render(op(&left, &right), false),
            extreme[&format!("{name} i64")],
            "{name}"
        );
    }
}

fn filled(shape: &[usize], value: f64) -> Tensor {
    let count: usize = shape.iter().product();
    tensor(&vec![value; count], shape, &F32_DTYPE)
}

#[test]
fn rank_nine_and_empty_shapes_match_libtorch() {
    let rank9 = rows("rank9", 1);
    let shapes = rows("shape", 2);
    let fill = |shape: &[usize]| {
        let count: usize = shape.iter().product();
        let values: Vec<f64> = (0..count).map(|index| ((index * 7) % 5) as f64).collect();
        tensor(&values, shape, &F32_DTYPE)
    };

    let left = fill(&[2, 1, 3, 1, 2, 1, 2, 1, 3]);
    let right = fill(&[1, 2, 3, 2, 1, 2, 1, 2, 1]);
    let probes: [(&str, Vec<usize>, Vec<usize>); 10] = [
        ("0,|0,", vec![0], vec![0]),
        ("0,|1,", vec![0], vec![1]),
        ("3,0,|1,", vec![3, 0], vec![1]),
        ("3,0,|3,1,", vec![3, 0], vec![3, 1]),
        ("0,3,|2,1,3,", vec![0, 3], vec![2, 1, 3]),
        ("1,0,1,|4,1,5,", vec![1, 0, 1], vec![4, 1, 5]),
        ("2,3,|3,2,", vec![2, 3], vec![3, 2]),
        ("0,|2,", vec![0], vec![2]),
        ("2,|0,3,", vec![2], vec![0, 3]),
        ("|0,", vec![], vec![0]),
    ];

    for runtime in runtimes(&DispatchMode::automatic()) {
        runtime.enter(|| {
            for (name, op) in OPS {
                assert_eq!(
                    render(op(&left, &right), false),
                    rank9[name],
                    "{name} rank nine"
                );
                for (tag, l, r) in &probes {
                    let got = render(op(&filled(l, 0.0), &filled(r, 1.0)), false);
                    assert_eq!(got, shapes[&format!("{name} {tag}")], "{name} {tag}");
                }
            }
        });
    }
}

#[test]
fn refusals_are_typed_and_leave_the_operands_whole() {
    let left = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let wrong = Tensor::from_slice(&[1.0f32, 2.0, 3.0]).unwrap();
    for (name, op) in OPS {
        let error = op(&left, &wrong).map(|_| ()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Shape, "{name}");
        assert_eq!(left.to_vec::<f32>().unwrap(), [1.0, 2.0]);
        assert_eq!(wrong.to_vec::<f32>().unwrap(), [1.0, 2.0, 3.0]);
    }
}
