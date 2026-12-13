pub(super) mod wide;

use crate::tensor::Tensor;

#[test]
fn slope_bits_select_the_negative_arm() {
    let input = Tensor::from_slice(&[1.0f32, 0.0, -2.0]).unwrap();
    let slope = f32::from_bits(0x3dcc_cccd);
    let output = input.leaky_relu(slope).unwrap();
    let values = output.to_vec::<f32>().unwrap();

    assert_eq!(values[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(values[1].to_bits(), 0.0f32.to_bits());
    assert_eq!(values[2].to_bits(), (-2.0f32 * slope).to_bits());

    assert_eq!(
        input
            .leaky_relu(f32::from_bits(slope.to_bits()))
            .unwrap()
            .to_vec::<f32>()
            .unwrap()[2]
            .to_bits(),
        values[2].to_bits()
    );
}
