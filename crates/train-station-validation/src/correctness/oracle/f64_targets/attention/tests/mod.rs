//! Attention enclosure fault tests.

use super::*;
use crate::correctness::oracle::{OracleStatus, score_targets};

#[test]
fn attention_seeded_forward_and_vjp_oracles_reject_large_faults() {
    let (_, operands, attributes, seed) = crate::correctness::dtype_f64::attention::fixtures()
        .into_iter()
        .find(|row| row.0 == "tail")
        .unwrap();
    let evaluation = evaluate(&operands, (&attributes, Some(&seed)), false).unwrap();
    let (output, gradients) = evaluation.midpoints();
    let forward = forward(&operands, &attributes).unwrap();
    let slots = vjp(&operands, &seed, &attributes).unwrap();

    for (targets, values) in std::iter::once((&forward.targets, &output)).chain(
        slots
            .iter()
            .zip(&gradients)
            .map(|(slot, values)| (&slot.targets, values)),
    ) {
        let bytes: Vec<_> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();

        assert_eq!(
            score_targets(targets, &bytes, false).status,
            OracleStatus::Pass
        );

        let mut fault = bytes;
        fault[..8].copy_from_slice(&100.0f64.to_le_bytes());

        assert_eq!(
            score_targets(targets, &fault, false).status,
            OracleStatus::Fail
        );
    }

    for brain in [false, true] {
        let evaluation = evaluate(&operands, (&attributes, Some(&seed)), true).unwrap();
        let (output, gradients) = evaluation.midpoints();

        for (slot, values) in std::iter::once((None, &output)).chain(
            gradients
                .iter()
                .enumerate()
                .map(|(slot, values)| (Some(slot), values)),
        ) {
            let bytes: Vec<_> = values
                .iter()
                .flat_map(|&value| {
                    crate::correctness::dtype_half::encode(value, brain).to_le_bytes()
                })
                .collect();

            assert!(evaluation.accepts_half(&bytes, slot, brain));

            let mut fault = bytes;
            fault[..2].copy_from_slice(
                &crate::correctness::dtype_half::encode(100.0, brain).to_le_bytes(),
            );

            assert!(!evaluation.accepts_half(&fault, slot, brain));
        }
    }
}
