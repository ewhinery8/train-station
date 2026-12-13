use crate::correctness::oracle::eval_vjp::evaluate_vjp;

#[test]
fn width_three_unit_seed_is_coverage() {
    let attributes = words(&[0, 3, 1]);
    let grads = evaluate_vjp(
        "unfold",
        &[vec![0.0, 1.0, 2.0, 3.0, 4.0]],
        &[vec![5]],
        &[1.0; 9],
        &attributes,
    )
    .expect("unfold oracle");
    assert_eq!(grads[0], vec![1.0, 2.0, 3.0, 2.0, 1.0]);
}

fn words(values: &[i64]) -> Vec<u8> {
    let mut bytes = Vec::new();

    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    bytes
}
