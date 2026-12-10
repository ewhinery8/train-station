use train_station::Tensor;

use super::apply;

#[test]
fn storage_probes_preserve_bits_and_snapshot_ownership() {
    for shape in [vec![], vec![0], vec![3, 5]] {
        let count = shape.iter().product::<usize>();
        let input = Tensor::from_iter(
            (0..count).map(|index| if index == 0 { -0.0 } else { index as f32 }),
            &shape,
        )
        .unwrap();
        let input = if shape.len() == 2 {
            input.transpose(0, 1).unwrap()
        } else {
            input
        };
        let expected: Vec<_> = input
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();

        for mode in 0..4 {
            let output = apply(&input, mode).unwrap();
            assert_eq!(output.shape(), input.shape());
            assert_eq!(
                output
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(output.transfer().is_ok());
        }
    }
}
