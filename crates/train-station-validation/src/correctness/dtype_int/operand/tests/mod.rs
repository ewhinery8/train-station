use super::*;

#[test]
fn views_import_with_the_declared_layout_and_elements() {
    let elements: Vec<Vec<u8>> = (0u16..6)
        .map(|value| (value * 257).to_le_bytes().to_vec())
        .collect();
    let transposed = Operand::new("t", "u16", &[2, 3], &elements).transposed();
    let offset = Operand::new("o", "u16", &[3], &elements[..3]).offset(2);
    let expanded = Operand::new("e", "u16", &[1, 3], &elements[..3]).expanded(&[2, 3]);
    let fixture = fixture(&[transposed.clone(), offset.clone(), expanded.clone()]).unwrap();
    let tensors = fixture.import().unwrap();

    for (operand, tensor) in [transposed, offset, expanded].iter().zip(&tensors) {
        let got: Vec<Vec<u8>> = tensor
            .to_vec::<u16>()
            .unwrap()
            .iter()
            .map(|value| value.to_le_bytes().to_vec())
            .collect();
        assert_eq!(got, operand.logical());
        assert_eq!(tensor.shape(), operand.view_shape());
    }
}
