//! The seeded-backward observation of a same-half row for the half floor `remainder` gradient
//! expectations: forward, per-operand cotangent, dtype, shape and source checks.

use super::super::{GradientScenario, accumulated};
use crate::correctness::dtype_half::fmod::{Cotangent, matches_cotangent, seed_fixture};
use crate::correctness::dtype_half::quotient::existing_gradient;
use crate::worker::EncodedTensor;
use crate::worker::process::encode_tensor_bytes;

pub(super) fn encoded(tensor: &train_station::Tensor) -> EncodedTensor {
    EncodedTensor::new(
        tensor.shape().iter().map(|&dim| dim as u64).collect(),
        encode_tensor_bytes(tensor).unwrap(),
    )
}

/// One seeded backward of a same-half row under `tracked`: the candidate forward equals the
/// independent expectation, each requested operand holds its independent cotangent (added onto a
/// finite pre-existing gradient when `populated`, one rounding in the operand's dtype) in its own
/// dtype and shape, an unrequested operand has none and no source changes.
pub(super) fn observe(row: &GradientScenario, tracked: u8, populated: bool) -> usize {
    let requested = |slot: usize| tracked & (1 << slot) != 0;
    let mut observations = 0;

    for vjp in &row.vjps {
        let inputs: Vec<_> = row
            .fixture()
            .import()
            .unwrap()
            .into_iter()
            .enumerate()
            .map(|(slot, input)| input.requires_grad(requested(slot)).unwrap())
            .collect();
        let before: Vec<_> = inputs.iter().map(encoded).collect();
        let slots = [&vjp.dividend, &vjp.divisor];

        if populated {
            for (slot, input) in inputs
                .iter()
                .enumerate()
                .filter(|(slot, _)| requested(*slot))
            {
                let cotangent = slots[slot].as_ref().unwrap();
                let seed = seed_fixture(&existing_gradient(cotangent), cotangent.dtype)
                    .import()
                    .unwrap()
                    .remove(0);
                input
                    .backward_with(train_station::BackwardOptions::new().with_seed(seed))
                    .unwrap();
            }
        }

        let output = inputs[0].remainder(&inputs[1]).unwrap();
        let expected = &row.forward.expected;
        assert_eq!(
            output.dtype().name(),
            row.forward.half,
            "{}",
            row.forward.name
        );
        assert!(
            crate::correctness::half_quotient::matches(
                expected,
                row.forward.half,
                output.dtype().name(),
                &encoded(&output)
            ),
            "{} candidate forward",
            row.forward.name
        );

        let seed = vjp
            .seed_fixture(row.forward.half)
            .import()
            .unwrap()
            .remove(0);
        let outcome = output.backward_with(train_station::BackwardOptions::new().with_seed(seed));

        if tracked == 0 {
            assert_eq!(
                outcome.expect_err("an untracked output has no edge").kind(),
                train_station::ErrorKind::Gradient
            );
            continue;
        }

        outcome.unwrap_or_else(|error| panic!("{} backward: {error}", row.forward.name));
        for (slot, input) in inputs.iter().enumerate() {
            assert_eq!(encoded(input), before[slot], "{} source", row.forward.name);
            if !requested(slot) {
                assert!(input.grad().is_none(), "{} absent {slot}", row.forward.name);
                continue;
            }

            let gradient = input.grad().unwrap();
            let cotangent = slots[slot].as_ref().unwrap();
            let want = if populated {
                Cotangent {
                    dtype: cotangent.dtype,
                    expected: accumulated(cotangent),
                    native: None,
                }
            } else {
                cotangent.clone()
            };

            assert!(
                matches_cotangent(&want, gradient.dtype().name(), &encoded(&gradient)),
                "{} {} slot {slot} tracked={tracked} populated={populated}",
                row.forward.name,
                vjp.seed_name
            );
        }

        observations += 1;
    }

    observations
}
