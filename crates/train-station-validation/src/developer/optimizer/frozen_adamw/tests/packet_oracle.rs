//! AdamW permits its public primitive rounding; packet structure and supplied gradients stay exact.

use super::{CheckStatus, ComparisonPolicy, compare_values, encoded, shape};

fn tensor<'a>(packet: &'a [i64], at: &mut usize, parameter: usize) -> Result<&'a [i64], String> {
    let expected = shape(parameter);
    let count: usize = expected.iter().product();
    let header: Vec<_> = std::iter::once(expected.len() as i64)
        .chain(expected.iter().map(|&extent| extent as i64))
        .chain(std::iter::once(count as i64))
        .collect();

    if packet.get(*at..*at + header.len()) != Some(header.as_slice()) {
        return Err(format!("tensor metadata differs at packet word {}", *at));
    }
    *at += header.len();
    let values = packet
        .get(*at..*at + count)
        .ok_or_else(|| format!("truncated tensor at packet word {}", *at))?;

    if let Some(index) = values.iter().position(|&word| u32::try_from(word).is_err()) {
        return Err(format!(
            "noncanonical F32 bitword at packet word {}",
            *at + index
        ));
    }

    *at += count;
    Ok(values)
}

fn exact(candidate: &[i64], reference: &[i64]) -> Result<(), String> {
    if let Some(index) = candidate
        .iter()
        .zip(reference)
        .position(|(candidate, reference)| candidate != reference)
    {
        return Err(format!(
            "slot {index}: candidate={:#x} reference={:#x}",
            candidate[index], reference[index]
        ));
    }
    Ok(())
}

pub(super) fn compare(
    candidate: &[i64],
    reference: &[i64],
    (variant, control): (u32, u32),
) -> Result<(), String> {
    let header = [1, i64::from(variant), i64::from(control), 4, 12];

    if candidate.get(..5) != Some(&header) || reference.get(..5) != Some(&header) {
        return Err("AdamW packet header differs".into());
    }
    let mut offsets = [5, 5];
    for update in 0..4 {
        for parameter in 0..12 {
            let present = control & 1 == 0 || parameter != 11;
            let markers = [
                if present { update as i64 + 1 } else { 0 },
                i64::from(present),
            ];

            for (packet, at) in [candidate, reference].into_iter().zip(&mut offsets) {
                if packet.get(*at..*at + 2) != Some(&markers) {
                    return Err(format!(
                        "update={update} parameter={parameter}: clock/presence differs"
                    ));
                }
                *at += 2;
            }

            let fields: &[&str] = if present {
                &["parameter", "gradient", "first", "second"]
            } else {
                &["parameter", "first", "second"]
            };

            for &field in fields {
                let actual = tensor(candidate, &mut offsets[0], parameter)?;
                let expected = tensor(reference, &mut offsets[1], parameter)?;

                let result = if variant != 1 || field == "gradient" {
                    exact(actual, expected)
                } else {
                    let actual: Vec<_> = actual
                        .iter()
                        .map(|&word| f32::from_bits(word as u32))
                        .collect();
                    let expected: Vec<_> = expected
                        .iter()
                        .map(|&word| f32::from_bits(word as u32))
                        .collect();
                    let dimensions: Vec<_> = shape(parameter)
                        .iter()
                        .map(|&extent| extent as u64)
                        .collect();
                    let comparison = compare_values(
                        &[encoded(&dimensions, &actual)],
                        &[encoded(&dimensions, &expected)],
                        ComparisonPolicy::F32,
                    );

                    if comparison.status() == CheckStatus::Pass {
                        Ok(())
                    } else {
                        Err(format!("F32 policy failed: {:?}", comparison.metrics()))
                    }
                };
                result.map_err(|reason| {
                    format!("update={update} parameter={parameter} field={field}: {reason}")
                })?;
            }
        }
    }

    if offsets != [candidate.len(), reference.len()] {
        return Err("trailing AdamW packet words".into());
    }

    Ok(())
}

#[test]
fn packet_policy_rejects_changed_lifecycle_shape_gradient_and_state() {
    let packet = super::run(1, 0);
    assert!(compare(&packet, &packet, (1, 0)).is_ok());

    for index in [0, 5, 7, 4111, 11] {
        let mut changed = packet.clone();
        changed[index] = if index == 11 {
            i64::from(10.0f32.to_bits())
        } else {
            changed[index] + 1
        };
        assert!(
            compare(&changed, &packet, (1, 0)).is_err(),
            "accepted changed slot {index}"
        );
    }

    let separate = super::run(0, 0);
    let mut changed = separate.clone();
    changed[11] += 1;
    assert!(compare(&changed, &separate, (0, 0)).is_err());
}
