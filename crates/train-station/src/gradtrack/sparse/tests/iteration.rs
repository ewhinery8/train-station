//! Public iteration consumer of native-width sparse accumulation.

use crate::{BackwardOptions, Tensor};

#[test]
fn f64_scalar_axis_offset_and_transposed_items_keep_signed_seed_precision() {
    let fine = 2.0f64.powi(-40);
    for mode in 0..4 {
        let count = if mode == 3 { 14 } else { 12 };
        let shape = if mode == 3 { vec![14] } else { vec![3, 4] };
        let base = Tensor::from_iter((0..count).map(|index| index as f64 / 8.0), &shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let view = match mode {
            2 => base.transpose(0, 1).unwrap(),
            3 => base.narrow(0, 1, 12).unwrap(),
            _ => base.clone(),
        };
        let items: Vec<_> = match mode {
            1 => view.iter_axis(1).unwrap().collect(),
            2 => view.iter_axis(0).unwrap().collect(),
            _ => view.iter().collect(),
        };

        let first = &items[0];
        let last = items.last().unwrap();
        first.retain_grad().unwrap();
        last.retain_grad().unwrap();
        let output = Tensor::stack(&[first, last], 0).unwrap();

        let weights = if mode == 1 || mode == 2 {
            vec![1.0 + fine, -0.25, 0.5, fine, -2.0, 3.5]
        } else {
            vec![1.0 + fine, -fine]
        };
        let seed = Tensor::from_iter(weights.iter().copied(), output.shape()).unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                retain: true,
            })
            .unwrap();

        let mut expected = vec![0.0f64; count];
        let indices = if mode == 1 || mode == 2 {
            vec![0, 4, 8, 3, 7, 11]
        } else if mode == 3 {
            vec![1, 12]
        } else {
            vec![0, 11]
        };

        for (index, &weight) in indices.into_iter().zip(&weights) {
            expected[index] = weight;
        }

        let bits = |tensor: &Tensor| {
            tensor
                .to_vec::<f64>()
                .unwrap()
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        };

        assert_eq!(
            bits(&base.grad().unwrap()),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "mode {mode}"
        );

        let half = weights.len() / 2;
        assert_eq!(
            bits(&first.grad().unwrap()),
            weights[..half]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            bits(&last.grad().unwrap()),
            weights[half..]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        assert_eq!(
            bits(&base.grad().unwrap()),
            expected
                .iter()
                .map(|value| (value + value).to_bits())
                .collect::<Vec<_>>()
        );
    }
}
