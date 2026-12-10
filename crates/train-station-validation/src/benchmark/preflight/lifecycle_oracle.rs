//! Independent analytic checks of phase counts, gradients and owning handoff results.

use super::frozen::LIMITS;
use super::invalid;
use crate::ValidationError;
use crate::worker::stages::StageSet;
use crate::worker::{CaseRequest, EncodedTensor};

pub(super) fn validate(
    request: &CaseRequest,
    values: &[EncodedTensor],
) -> Result<(), ValidationError> {
    if request.operation_name() != "graph_probe" {
        return Ok(());
    }

    let (attributes, remainder) = request.attributes().as_chunks::<4>();
    if !remainder.is_empty() {
        return Ok(());
    }

    let words: Vec<_> = attributes
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();

    match words.first() {
        Some(36) => functional_packet(&words, values)?,
        Some(29) => {
            if words.len() != 7
                || words[1] != 1
                || words[2] >= 16
                || words[3] > 8
                || words[4] > 1
                || words[5] > 1
                || (if words[3] == 8 {
                    words[6] != 0
                } else {
                    !(1..=4).contains(&words[6])
                })
            {
                return Err(invalid("memory lifecycle oracle attributes differ"));
            }

            let observed = packet(values, 48)?;

            if observed != memory_packet(words[2], words[4] != 0) {
                return Err(invalid(
                    "memory phases, live output values or gradient presence differ",
                ));
            }
        }
        Some(30) => {
            if words.len() != 5
                || words[1] != 1
                || !matches!(words[2], 17 | 9_625_000 | 38_500_000)
                || !matches!(words[3], 1 | 2)
                || !matches!(words[4], 1 | 4)
            {
                return Err(invalid("handoff lifecycle oracle attributes differ"));
            }

            let stages = StageSet::decode(
                request.fixture(),
                request.timing().expect("lifecycle"),
                LIMITS,
            )?;
            let bases = stages.stages()[0].inputs().bases();

            if bases.len() != 1
                || bases[0].dtype() != "f32"
                || bases[0].bytes().len() != words[2] as usize * 4
            {
                return Err(invalid("handoff lifecycle raw source differs"));
            }

            let raw = bases[0].bytes().as_chunks::<4>().0;
            let expected = raw
                .iter()
                .map(|bytes| f64::from(f32::from_le_bytes(*bytes)))
                .sum::<f64>();
            let scale = raw
                .iter()
                .map(|bytes| f64::from(f32::from_le_bytes(*bytes)).abs())
                .sum::<f64>();

            for (ordinal, row) in packet(values, words[3] as usize * 4)?
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                if row[0] != ordinal as f64
                    || row[1] != f64::from(words[2])
                    || row[3] != 1.0
                    || !row[2].is_finite()
                    || (row[2] - expected).abs() > 8.0 * f64::from(f32::EPSILON) * scale.max(1.0)
                {
                    return Err(invalid(
                        "handoff completion, Sum, release or acknowledgement differs",
                    ));
                }
            }
        }
        _ => {}
    }

    Ok(())
}

fn functional_packet(words: &[u32], values: &[EncodedTensor]) -> Result<(), ValidationError> {
    if words.len() != 4 || words[1] != 1 || words[2] > 1 || !matches!(words[3], 1 | 8 | 64) {
        return Err(invalid("functional-item-vjp oracle attributes differ"));
    }

    let [value] = values else {
        return Err(invalid("functional-item-vjp oracle requires one packet"));
    };

    let length = 7 + 512 * 512;
    if value.shape() != [length as u64] || value.bytes().len() != length * 8 {
        return Err(invalid("functional-item-vjp packet metadata differs"));
    }

    let packet: Vec<_> = value
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| i64::from_le_bytes(*word))
        .collect();

    if packet[..7] != [1, i64::from(words[2]), i64::from(words[3]), 512, 512, 0, 0] {
        return Err(invalid(
            "functional-item-vjp lifecycle or implicit slot flags differ",
        ));
    }

    let mut expected = vec![0i64; 512 * 512];
    for index in 0..words[3] as usize {
        let bits = i64::from((index as f32 + 2.0).to_bits());
        if words[2] == 0 {
            expected[index * 4093] = bits;
        } else {
            for row in 0..512 {
                expected[row * 512 + index * 7] = bits;
            }
        }
    }

    if packet[7..] != expected {
        return Err(invalid(
            "functional-item-vjp seeded parent gradient differs from analytic sparse oracle",
        ));
    }

    Ok(())
}

fn packet(values: &[EncodedTensor], count: usize) -> Result<Vec<f64>, ValidationError> {
    let [value] = values else {
        return Err(invalid("lifecycle must publish one phase packet"));
    };

    if value.shape() != [count as u64] || value.bytes().len() != count * 8 {
        return Err(invalid("lifecycle phase packet geometry differs"));
    }

    Ok(value
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect())
}

pub(super) fn memory_packet(case: u32, small: bool) -> Vec<f64> {
    let (outputs, elements, sum, gradients) = match case {
        0 => (1., 1., 1., 0.),
        1 => (6., 69682., 69682., 0.),
        3 => (16., 262144., 262144., 0.),
        4 | 8 => (1., 16384., 16384., 16384.),
        5 => (1., 4225., 549250., 0.),
        6 => (1., 8450., 1098500., 0.),
        7 | 11 => (0., 0., 0., 0.),
        10 => (48., 3145728., 3145728., 0.),
        13 => (1., 262144., 262144., 0.),
        14 => (1., 524288., 524288., 0.),
        _ => (1., 16384., 16384., 0.),
    };

    let count = if small {
        4.
    } else if case == 10 {
        32768.
    } else {
        1024.
    };

    let mut packet = vec![0.; 6];
    for phase in [1., 2.] {
        packet.extend([phase, outputs, elements, sum, gradients, 2. * gradients]);
    }
    packet.extend([3., 0., 0., 0., 0., 0.]);
    packet.extend([4., count, 16. * count, 16. * count, 0., 0.]);
    packet.extend([5., 0., 0., 0., 0., 0.]);
    packet.extend([6., outputs, elements, sum, gradients, 2. * gradients]);
    packet.extend([7., 0., 0., 0., 0., 0.]);

    packet
}

pub(super) fn compare_handoff(
    request: &CaseRequest,
    expected: &[EncodedTensor],
    observed: &[EncodedTensor],
) -> Result<bool, ValidationError> {
    if request.operation_name() != "graph_probe"
        || request.attributes().get(..4) != Some(30u32.to_le_bytes().as_slice())
    {
        return Ok(false);
    }

    let sums = |values: &[EncodedTensor]| {
        EncodedTensor::new(
            vec![values[0].shape()[0] / 4],
            values[0]
                .bytes()
                .as_chunks::<32>()
                .0
                .iter()
                .flat_map(|row| {
                    (f64::from_le_bytes(row[16..24].try_into().expect("packet Sum width")) as f32)
                        .to_le_bytes()
                })
                .collect(),
        )
    };

    let check = crate::correctness::compare_values(
        &[sums(expected)],
        &[sums(observed)],
        crate::correctness::value_policy("sum"),
    );
    if check.status() != crate::correctness::CheckStatus::Pass {
        return Err(invalid("handoff Sum differs between real roles"));
    }

    Ok(true)
}
