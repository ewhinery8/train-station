#[test]
fn higher_order_analytic_gate_rejects_a_detached_zero_gradient() {
    for case in crate::correctness::seed_graphs::higher_cases().unwrap() {
        let expected = super::higher_analytic(&case).unwrap();
        if expected.bytes().is_empty() {
            continue;
        }

        let fault = crate::worker::EncodedTensor::new(
            expected.shape().to_vec(),
            vec![0; expected.bytes().len()],
        );

        let rows = super::higher_rows(&case, &[fault], Some(&[expected])).unwrap();
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|row| row.status == crate::correctness::CheckStatus::Fail)
        );
    }
}
