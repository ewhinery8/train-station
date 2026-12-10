use train_station::{BackwardOptions, Tensor, no_grad};

#[test]
fn unique_destination_keeps_its_buffer_and_shared_saved_and_offset_targets_keep_snapshots() {
    let _guard = no_grad();
    let values = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        f32::MIN_POSITIVE,
        f32::INFINITY,
        f32::from_bits(0xff80_1234),
        f32::from_bits(0x7fc0_5678),
        1.0,
    ];
    let other = Tensor::from_slice(&[
        1.0f32,
        -0.0,
        0.25,
        -0.25,
        0.0,
        f32::NEG_INFINITY,
        1.0,
        f32::from_bits(0xffc0_1234),
        f32::from_bits(0x7f80_1234),
    ])
    .unwrap();
    let mut unique = Tensor::from_slice(&values).unwrap();
    let address = unique.host_read::<f32>().unwrap().as_ref().as_ptr();

    super::with_reuse(|| super::add(&mut unique, &other)).unwrap();

    assert_eq!(
        unique.host_read::<f32>().unwrap().as_ref().as_ptr(),
        address
    );
    let expected = Tensor::from_slice(&values).unwrap().add(&other).unwrap();
    assert_eq!(bits(&unique), bits(&expected));

    for mode in 0..3 {
        let base = Tensor::from_slice(&values).unwrap();
        let tracked = {
            let _record = train_station::enable_grad();
            base.clone().requires_grad(true).unwrap()
        };
        let saved = if mode == 1 {
            let _record = train_station::enable_grad();
            Some(tracked.square().unwrap())
        } else {
            None
        };
        let mut target = if mode == 2 {
            base.narrow(0, 1, 4).unwrap()
        } else if mode == 1 {
            tracked.detach()
        } else {
            base.clone()
        };
        let rhs = if mode == 2 {
            other.narrow(0, 1, 4).unwrap()
        } else {
            other.clone()
        };
        let expected = target.add(&rhs).unwrap();

        super::with_reuse(|| super::add(&mut target, &rhs)).unwrap();

        assert_eq!(bits(&target), bits(&expected));
        assert_eq!(
            bits(&base),
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );

        if let Some(saved) = saved {
            saved
                .backward_with(
                    BackwardOptions::new().with_seed(Tensor::ones(&[values.len()]).unwrap()),
                )
                .unwrap();
            assert!(tracked.grad().is_some());
        }
    }
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}
