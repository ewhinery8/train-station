//! Empty iterator cotangents keep the parent's half-precision domain.

use train_station::{
    BF16_DTYPE, BackwardOptions, F16_DTYPE, F32_DTYPE, GradientOptions, Tensor, TensorOptions,
};

#[test]
fn empty_item_gradient_preserves_half_domain() {
    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let options = TensorOptions::new(dtype);
        for (shape, axis) in [([2, 0], 0), ([0, 2], 1), ([2, 2], 0)] {
            let parent = Tensor::zeros_with(&shape, options)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let mut items = parent.iter_axis(axis).unwrap();
            let first = items.next().unwrap();
            let second = items.next().unwrap();
            assert!(items.next().is_none());

            let output = first.add(&second).unwrap();
            let seed = Tensor::ones_with(output.shape(), options).unwrap();

            for pass in 1..=2 {
                let before = parent.grad().map(|gradient| values(&gradient));
                let functional = Tensor::gradients(
                    &[&output],
                    &[&parent],
                    GradientOptions::new().with_seeds(vec![seed.clone()]),
                )
                .unwrap();
                let gradient = functional[0].as_ref().unwrap();
                assert_eq!(gradient.shape(), parent.shape());
                assert_eq!(gradient.dtype(), dtype);
                assert_eq!(gradient.device(), parent.device());
                assert_eq!(values(gradient), vec![1.0; parent.numel()]);
                assert_eq!(parent.grad().map(|gradient| values(&gradient)), before);

                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(seed.clone())
                            .with_retain(true),
                    )
                    .unwrap();
                let gradient = parent.grad().unwrap();
                assert_eq!(gradient.shape(), parent.shape());
                assert_eq!(gradient.dtype(), dtype);
                assert_eq!(gradient.device(), parent.device());
                assert_eq!(values(&gradient), vec![pass as f32; parent.numel()]);
            }
        }
    }
}

fn values(tensor: &Tensor) -> Vec<f32> {
    tensor.cast(&F32_DTYPE).unwrap().to_vec::<f32>().unwrap()
}
