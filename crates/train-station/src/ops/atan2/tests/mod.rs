pub(super) mod dtype;

use crate::tensor::Tensor;

#[test]
fn atan2_empty_axis_with_one_yields_zero() {
    let y = Tensor::zeros(&[0, 3]).unwrap();
    let x = Tensor::ones(&[1, 3]).unwrap();

    let out = y.atan2(&x).unwrap();

    assert_eq!(out.shape(), &[0, 3]);
    assert_eq!(out.numel(), 0);
}

#[test]
fn atan2_quadrants_match_annex_f() {
    let cases = [
        (0.0f32, 1.0f32, 0x0000_0000),
        (-0.0, 1.0, 0x8000_0000),
        (1.0, 0.0, 0x3fc9_0fdb),
        (-1.0, 0.0, 0xbfc9_0fdb),
        (0.0, -1.0, 0x4049_0fdb),
        (1.0, 1.0, 0x3f49_0fdb),
    ];

    for (y, x, bits) in cases {
        let out = Tensor::from_slice(&[y])
            .unwrap()
            .atan2(&Tensor::from_slice(&[x]).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert_eq!(out[0].to_bits(), bits, "atan2({y}, {x})");
    }
}

#[test]
fn atan2_inplace_does_not_expand_target() {
    let mut target = Tensor::from_slice(&[1.0f32, -1.0]).unwrap();
    let other = Tensor::from_slice(&[1.0f32]).unwrap();

    target.atan2_(&other).unwrap();

    assert_eq!(target.shape(), &[2]);
}
