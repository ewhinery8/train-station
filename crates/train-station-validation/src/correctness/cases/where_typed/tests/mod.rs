use super::scenarios;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn typed_where_cells_and_fault_controls_are_complete() {
    assert_eq!(scenarios().len(), 144);
    let ledger = crate::correctness::shipping_ledger();

    for scenario in scenarios() {
        let rows = scenario.rows();
        for row in rows {
            assert!(ledger.rows().iter().any(|actual| actual.id() == row.id()));
        }

        scenario.fixture().encode().unwrap();
        let expected = scenario.expected_output();
        assert!(judge_outputs(std::slice::from_ref(&expected), &expected));
        assert!(!judge_outputs(&[], &expected));

        if !expected.bytes().is_empty() {
            let mut bytes = expected.bytes().to_vec();
            bytes[0] ^= 1;
            assert!(!judge_outputs(
                &[EncodedTensor::new(expected.shape().to_vec(), bytes)],
                &expected
            ));
        }

        if scenario.gradient {
            let expected = scenario.expected_grads();
            assert!(judge_grads(&expected, &expected));
            let mut altered = expected.clone();
            let branch = if scenario.requested(0) { 0 } else { 2 };
            altered[branch] = GradSlot::Unused;
            assert!(!judge_grads(&altered, &expected));
        }
    }
}
