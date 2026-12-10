use crate::BackwardOptions;
use crate::tensor::Tensor;

#[test]
fn relu_zero_subgradient_and_signed_zero() {
    let input = Tensor::from_slice(&[1.0f32, 0.0, -0.0, -2.0, f32::NAN]).unwrap();
    let values = input.relu().unwrap().to_vec::<f32>().unwrap();

    assert_eq!(values[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(values[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(values[2].to_bits(), (-0.0f32).to_bits());
    assert_eq!(values[3].to_bits(), 0.0f32.to_bits());
    assert!(values[4].is_nan());

    let tracked = Tensor::from_slice(&[1.0f32, 0.0, -2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = tracked.relu().unwrap();
    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::from_slice(&[f32::INFINITY, f32::INFINITY, f32::INFINITY]).unwrap()),
            ..BackwardOptions::default()
        })
        .unwrap();

    let grad = tracked.grad().unwrap().to_vec::<f32>().unwrap();
    assert_eq!(grad[0].to_bits(), f32::INFINITY.to_bits());
    assert_eq!(grad[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(grad[2].to_bits(), 0.0f32.to_bits());

    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        -f32::MAX,
        1.0,
        -1.0,
    ];

    let got = Tensor::from_slice(&specials)
        .unwrap()
        .relu()
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    for (input, output) in specials.iter().zip(&got) {
        let oracle = if input.is_nan() || !(input.is_sign_negative() && *input != 0.0) {
            *input
        } else {
            0.0
        };
        assert_eq!(
            output.to_bits(),
            oracle.to_bits(),
            "relu({input:?}) bits {:08x} vs {:08x}",
            output.to_bits(),
            oracle.to_bits()
        );
    }
}
