use crate::dtype::{Bool, C128};
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;

#[test]
fn mixed_width_views_broadcast_with_offsets_and_worker_teams() {
    for workers in [1, 4] {
        let runtime = Runtime::builder()
            .fusion(false)
            .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let (rows, columns) = (131, 257);
            let values: Vec<i128> = (0..rows * columns + 1)
                .map(|index| if index % 3 == 0 { i128::MIN } else { 0 })
                .collect();
            let left = Tensor::from_slice(&values)
                .unwrap()
                .slice(0, crate::SliceRange::new(1, values.len()))
                .unwrap()
                .reshape(&[rows, columns])
                .unwrap()
                .transpose(0, 1)
                .unwrap();
            let right_values: Vec<C128> = (0..rows)
                .map(|index| C128::new(-0.0, if index % 5 == 0 { f64::NAN } else { -0.0 }))
                .collect();
            let right = Tensor::from_slice(&right_values).unwrap();
            let mut expected_and = Vec::new();
            let mut expected_or = Vec::new();

            for column in 0..columns {
                for row in 0..rows {
                    let left_truth = values[row * columns + column + 1] != 0;
                    let right_truth = right_values[row].im != 0.0;
                    expected_and.push(Bool::from_bool(left_truth && right_truth));
                    expected_or.push(Bool::from_bool(left_truth || right_truth));
                }
            }

            let and = left.logical_and(&right).unwrap();
            let or = left.logical_or(&right).unwrap();

            assert_eq!(and.shape(), &[columns, rows]);
            assert_eq!(or.shape(), &[columns, rows]);
            assert_eq!(and.to_vec::<Bool>().unwrap(), expected_and);
            assert_eq!(or.to_vec::<Bool>().unwrap(), expected_or);
        });
    }
}

#[test]
fn packed_mixed_width_tail_reads_both_component_signs() {
    for length in 0..=65 {
        let left: Vec<u16> = (0..length)
            .map(|index| if index % 2 == 0 { 0 } else { u16::MAX })
            .collect();
        let right: Vec<C128> = (0..length)
            .map(|index| {
                C128::new(
                    -0.0,
                    if index % 3 == 0 {
                        f64::from_bits(1)
                    } else {
                        -0.0
                    },
                )
            })
            .collect();
        let expected: Vec<Bool> = left
            .iter()
            .zip(&right)
            .map(|(&left, right)| Bool::from_bool(left != 0 || right.im != 0.0))
            .collect();

        let left = Tensor::from_slice(&left).unwrap();
        let right = Tensor::from_slice(&right).unwrap();

        assert_eq!(
            left.logical_or(&right).unwrap().to_vec::<Bool>().unwrap(),
            expected
        );
    }
}
