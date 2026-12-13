//! Helpers shared by the four ordering test files (`lt`, `le`, `gt`, `ge`).

use std::collections::HashMap;

use train_station::Tensor;

use super::super::{Scenario, matches, scenarios};

pub(in super::super) fn encoded_shape(tensor: &Tensor) -> Vec<u64> {
    tensor.shape().iter().map(|&dim| dim as u64).collect()
}

/// Walks every `_reversefalse` row with its `_reversetrue` partner and returns the group count
/// and the groups whose two orders give the same result. `relation` holds the checks that are
/// specific to one comparison; it runs after the shape check and before the swapped-operand
/// plant check.
pub(in super::super) fn order_insensitive_groups(
    rows: &[Scenario],
    mut relation: impl FnMut(&Scenario, &Scenario, &str),
) -> (usize, Vec<String>) {
    let by_name: HashMap<_, _> = rows.iter().map(|row| (row.name.as_str(), row)).collect();
    let (mut total, mut groups) = (0, Vec::new());

    for row in rows {
        let Some(stem) = row.name.strip_suffix("_reversefalse") else {
            continue;
        };
        let reversed = by_name[format!("{stem}_reversetrue").as_str()];
        total += 1;

        assert_eq!(
            row.mathematical.shape(),
            reversed.mathematical.shape(),
            "{stem}"
        );
        relation(row, reversed, stem);

        if row.mathematical.bytes() == reversed.mathematical.bytes() {
            groups.push(stem.to_string());
        } else {
            // The reversed result is a swapped-operand plant the checker must reject.
            assert!(
                !matches(&row.mathematical, "bool", &reversed.mathematical),
                "{stem}"
            );
        }
    }

    (total, groups)
}

/// Strict orderings: no element is true in both orders, mathematically or natively.
pub(in super::super) fn assert_asymmetric(row: &Scenario, reversed: &Scenario, stem: &str) {
    for (forward, backward) in row
        .mathematical
        .bytes()
        .iter()
        .zip(reversed.mathematical.bytes())
    {
        assert_eq!(forward & backward, 0, "{stem} asymmetry");
    }

    if let (Some(forward), Some(backward)) = (&row.native, &reversed.native) {
        for (a, b) in forward.bytes().iter().zip(backward.bytes()) {
            assert_eq!(a & b, 0, "{stem} native asymmetry");
        }
    }
}

/// The `eq` fixtures keyed by the name the `label` comparison gives the same cell
/// (`half_equality_<cell>` becomes `half_<label>_<cell>`).
pub(in super::super) fn equality_by_name(label: &str) -> HashMap<String, Scenario> {
    scenarios()
        .into_iter()
        .map(|row| {
            (
                row.name
                    .replace("half_equality_", &format!("half_{label}_")),
                row,
            )
        })
        .collect()
}

/// Non-strict orderings are total on non-NaN pairs: an element is true in both orders exactly
/// where the converted values are equal, so both orders together reproduce the `eq` bytes.
pub(in super::super) fn assert_both_orders_are_eq(
    eq: &HashMap<String, Scenario>,
    label: &str,
    row: &Scenario,
    reversed: &Scenario,
    stem: &str,
) {
    let equal = &eq[&row.name].mathematical;
    for ((forward, backward), equal) in row
        .mathematical
        .bytes()
        .iter()
        .zip(reversed.mathematical.bytes())
        .zip(equal.bytes())
    {
        assert_eq!(
            forward & backward,
            *equal,
            "{stem} {label} both orders is eq"
        );
    }

    if let (Some(forward), Some(backward)) = (&row.native, &reversed.native) {
        let native_equal = eq[&row.name].native.as_ref().unwrap();
        for ((a, b), equal) in forward
            .bytes()
            .iter()
            .zip(backward.bytes())
            .zip(native_equal.bytes())
        {
            assert_eq!(a & b, *equal, "{stem} native {label} both orders is eq");
        }
    }
}
