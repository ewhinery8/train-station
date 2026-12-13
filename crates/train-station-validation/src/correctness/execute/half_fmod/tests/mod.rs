use super::{SplitOutcome, gradient_oracle, gradient_state};
use crate::correctness::CheckStatus;
use crate::correctness::dtype_half::arithmetic::{self, Arithmetic};
use crate::correctness::dtype_half::fmod::{self, Cotangent};
use crate::worker::{EncodedTensor, GradSlot};

/// The two operand cotangents of one seeded VJP.
type Pair<'a> = [&'a Option<Cotangent>; 2];

fn honest(pair: Pair<'_>) -> SplitOutcome {
    let slot = |cotangent: &Option<Cotangent>| match cotangent {
        Some(cotangent) => GradSlot::Defined(cotangent.expected.clone()),
        None => GradSlot::Unused,
    };

    SplitOutcome {
        outputs: Vec::new(),
        grads: pair.map(slot).to_vec(),
        paths: Vec::new(),
    }
}

fn with_slot(pair: Pair<'_>, slot: usize, replacement: GradSlot) -> SplitOutcome {
    let mut faulty = honest(pair);
    faulty.grads[slot] = replacement;

    faulty
}

fn with_bytes(pair: Pair<'_>, slot: usize, tensor: (&[u64], Vec<u8>)) -> SplitOutcome {
    let (shape, bytes) = tensor;

    with_slot(
        pair,
        slot,
        GradSlot::Defined(EncodedTensor::new(shape.to_vec(), bytes)),
    )
}

/// Whether the little-endian `element` of `dtype` is a NaN.
fn is_nan(dtype: &str, element: &[u8]) -> bool {
    match dtype {
        "f64" => f64::from_le_bytes(element.try_into().unwrap()).is_nan(),
        "f32" => f32::from_le_bytes(element.try_into().unwrap()).is_nan(),
        _ => {
            let bits = u16::from_le_bytes(element.try_into().unwrap());
            let (exponent, mantissa) = if dtype == "bf16" {
                (bits & 0x7f80 == 0x7f80, bits & 0x007f != 0)
            } else {
                (bits & 0x7c00 == 0x7c00, bits & 0x03ff != 0)
            };

            exponent && mantissa
        }
    }
}

#[test]
fn half_binary_gradient_gates_accept_the_oracle_and_reject_planted_faults() {
    let fmod_vjps = fmod::scenarios();
    let arithmetic_vjps: Vec<_> = Arithmetic::ALL
        .into_iter()
        .flat_map(arithmetic::scenarios)
        .collect();

    let mut pairs: Vec<Pair<'_>> = fmod_vjps
        .iter()
        .flat_map(|fixture| &fixture.vjps)
        .map(|vjp| [&vjp.dividend, &vjp.divisor])
        .collect();
    pairs.extend(
        arithmetic_vjps
            .iter()
            .flat_map(|fixture| &fixture.vjps)
            .map(|vjp| [&vjp.first, &vjp.second]),
    );

    let mut faults = 0;
    for pair in pairs {
        let outcome = honest(pair);
        assert_eq!(gradient_oracle(&outcome, Some(pair)).0, CheckStatus::Pass);
        assert_eq!(gradient_state(&outcome, Some(pair)).0, CheckStatus::Pass);

        for (slot, cotangent) in pair.into_iter().enumerate() {
            let Some(cotangent) = cotangent else {
                // An integer operand must stay without a gradient.
                let spurious = with_bytes(pair, slot, (&[], vec![0; 2]));
                assert_eq!(gradient_state(&spurious, Some(pair)).0, CheckStatus::Fail);
                faults += 1;
                continue;
            };
            let (shape, bytes) = (cotangent.expected.shape(), cotangent.expected.bytes());

            let missing = with_slot(pair, slot, GradSlot::Unused);
            assert_eq!(gradient_state(&missing, Some(pair)).0, CheckStatus::Fail);
            assert_eq!(gradient_oracle(&missing, Some(pair)).0, CheckStatus::Fail);

            // A gradient wider than the operand's dtype, as when the cast is skipped.
            let widened = with_bytes(pair, slot, (shape, [bytes, &[0; 8]].concat()));
            assert_eq!(gradient_oracle(&widened, Some(pair)).0, CheckStatus::Fail);
            faults += 3;

            // Flip the sign of the last element that is not a NaN (a NaN payload is no fault).
            let width =
                cotangent.expected.bytes().len() / shape.iter().product::<u64>().max(1) as usize;
            let flippable = (0..bytes.len() / width.max(1)).rev().find(|&index| {
                !is_nan(cotangent.dtype, &bytes[index * width..(index + 1) * width])
            });
            if let Some(index) = flippable {
                let mut flipped = bytes.to_vec();
                flipped[(index + 1) * width - 1] ^= 0x80;
                let faulty = with_bytes(pair, slot, (shape, flipped));
                assert_eq!(gradient_oracle(&faulty, Some(pair)).0, CheckStatus::Fail);
                faults += 1;
            }
        }
    }

    assert!(faults > 1000, "{faults}");
}
