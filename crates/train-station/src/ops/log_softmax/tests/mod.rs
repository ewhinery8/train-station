use crate::{BackwardOptions, ErrorKind, Tensor};
#[test]
fn huge_empty_rows_validate_axes_without_building_unrepresentable_row_counts() {
    let huge = usize::MAX / 16;
    for tracked in [false, true] {
        let source = Tensor::zeros(&[huge, huge, 0])
            .unwrap()
            .requires_grad(tracked)
            .unwrap();

        for axis in [0, 2, -1] {
            let output = source.log_softmax(axis).unwrap();
            assert_eq!(output.shape(), source.shape());
            assert!(output.to_vec::<f32>().unwrap().is_empty());

            if tracked {
                output
                    .backward_with(BackwardOptions {
                        seed: Some(Tensor::zeros(output.shape()).unwrap()),
                        retain: false,
                    })
                    .unwrap();

                assert!(source.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
                source.zero_grad().unwrap();
            }
        }

        assert_eq!(
            source.log_softmax(3).err().unwrap().kind(),
            ErrorKind::Index
        );
    }
}
