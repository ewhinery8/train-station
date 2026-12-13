//! The independent floor-remainder oracle and the planted faults it must reject, for the integer
//! `remainder` family tests.

use train_station::ErrorKind;

use super::exact;
use crate::correctness::dtype_int::grid;
use crate::correctness::dtype_int::{Expect, Scenario};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::numeric;

/// The width in bits and signedness of an integer dtype.
type Spec = (u32, bool);

/// An oracle with a planted fault: the result of one pair, or `None` for a rejection.
pub(super) type Fault = fn(Spec, i128, i128) -> Option<i128>;

fn floor_quotient(left: i128, right: i128) -> i128 {
    let quotient = left / right;
    if left % right != 0 && (left < 0) != (right < 0) {
        quotient - 1
    } else {
        quotient
    }
}

fn wrap((bits, signed): Spec, value: i128) -> i128 {
    let modulus = 1i128 << bits;
    let low = value.rem_euclid(modulus);
    if signed && low >= modulus / 2 {
        low - modulus
    } else {
        low
    }
}

pub(super) fn correct(spec: Spec, left: i128, right: i128) -> Option<i128> {
    (right != 0).then(|| wrap(spec, left - right * floor_quotient(left, right)))
}

pub(super) const FAULTS: [(&str, Fault); 6] = [
    ("truncating rule", |_, left, right| {
        (right != 0).then(|| left % right)
    }),
    ("correction without the sign test", |_, left, right| {
        (right != 0).then(|| {
            let modulus = left % right;
            if modulus != 0 {
                modulus + right
            } else {
                modulus
            }
        })
    }),
    ("unsigned read as signed", |spec, left, right| {
        let as_signed = |value: i128| wrap((spec.0, true), value);
        if spec.1 {
            correct(spec, left, right)
        } else {
            correct((spec.0, true), as_signed(left), as_signed(right))
                .map(|value| wrap(spec, value))
        }
    }),
    ("float quotient", |spec, left, right| {
        (right != 0).then(|| {
            let quotient = (left as f64 / right as f64).floor() as i128;
            wrap(spec, left - right * quotient)
        })
    }),
    ("minimum over minus one traps", |spec, left, right| {
        let minimum = -(1i128 << (spec.0 - 1));
        if spec.1 && left == minimum && right == -1 {
            None
        } else {
            correct(spec, left, right)
        }
    }),
    ("swallowed zero divisor", |spec, left, right| {
        if right == 0 {
            Some(0)
        } else {
            correct(spec, left, right)
        }
    }),
];

/// The pairs of a same-dtype integer row of at most 64 bits, in result order.
pub(super) fn pairs(scenario: &Scenario) -> Option<(Spec, Vec<(i128, i128)>)> {
    if matches!(
        scenario.expect,
        Expect::Error {
            kind: ErrorKind::Shape,
            ..
        }
    ) {
        return None;
    }

    let (first, second) = (&scenario.operands[0], &scenario.operands[1]);
    let entry = numeric(first.dtype());
    let spec = entry.int_spec()?;
    if first.dtype() != second.dtype() || spec.bits > 64 || entry.name == "bool" {
        return None;
    }

    let (left, right) = (
        (first.logical(), first.view_shape()),
        (second.logical(), second.view_shape()),
    );
    let shape = grid::broadcast_shape(&left.1, &right.1);
    let pairs = (0..shape_numel(&shape))
        .map(|position| {
            let left_bytes = &left.0[grid::broadcast_source(position, &left.1, &shape)];
            let right_bytes = &right.0[grid::broadcast_source(position, &right.1, &shape)];
            (
                exact(left_bytes, spec.signed),
                exact(right_bytes, spec.signed),
            )
        })
        .collect();

    Some(((spec.bits, spec.signed), pairs))
}

pub(super) fn rejects(scenario: &Scenario, fault: Fault) -> bool {
    let Some((spec, pairs)) = pairs(scenario) else {
        return false;
    };

    match &scenario.expect {
        Expect::Value { bytes, .. } => {
            let width = bytes.len() / pairs.len().max(1);
            pairs
                .iter()
                .zip(bytes.chunks_exact(width.max(1)))
                .any(|(&(left, right), want)| {
                    fault(spec, left, right).map(|value| wrap(spec, value))
                        != Some(exact(want, spec.1))
                })
        }
        Expect::Error {
            index: Some(index), ..
        } => {
            pairs
                .iter()
                .position(|&(left, right)| fault(spec, left, right).is_none())
                != Some(*index)
        }
        Expect::Error { .. } => false,
    }
}
