use super::*;

#[test]
fn views_import_with_the_declared_layout_and_values() {
    let transposed = Operand::wide("t", &[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).transposed();
    let offset = Operand::wide("o", &[3], vec![7.0, 8.0, 9.0]).offset(2);
    let expanded = Operand::narrow("e", &[1, 3], vec![1.0, 2.0, 3.0]).expanded(&[2, 3]);
    let matrix = Operand::wide("matrix", &[2, 2], vec![1.0, 2.0, 3.0, 4.0]).offset(3);
    let fixture =
        fixture(&[transposed.clone(), offset.clone(), expanded.clone(), matrix]).expect("fixture");
    let tensors = fixture.import().expect("import");

    assert_eq!(
        tensors[0].to_vec::<f64>().unwrap(),
        transposed.logical_values()
    );
    assert_eq!(tensors[1].to_vec::<f64>().unwrap(), offset.logical_values());
    let widened: Vec<f64> = tensors[2]
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect();
    assert_eq!(widened, expanded.logical_values());
    assert_eq!(expanded.view_shape(), [2, 3]);
    assert_eq!(widened, [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    assert_eq!(tensors[3].shape(), &[2, 2]);
    assert_eq!(tensors[3].layout().byte_offset(), 48);
    assert_eq!(tensors[3].to_vec::<f64>().unwrap(), [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn aliases_share_one_base_and_leaf() {
    let first = Operand::wide("x", &[2], vec![1.0, 2.0]).tracked();
    let second = first.alias("y");
    let fixture = fixture(&[first, second]).expect("fixture");

    assert_eq!(fixture.bases().len(), 1);
    assert_eq!(
        fixture.tensors()[0].leaf_id(),
        fixture.tensors()[1].leaf_id()
    );
}
