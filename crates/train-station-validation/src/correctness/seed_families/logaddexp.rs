//! Cancellation fixtures for `logaddexp`. Length 17 is the SIMD tail.
//!
//! Two families share four layouts (`tail`, `seed`, `broadcast`, `stride`). `cancel` holds
//! equal operands at `-ln 2` and its neighbors. `near_root` holds unequal operands whose sum
//! is near zero: gaps from `1e-4` to `20`, plus the pairs the 9 October review measured at 448,
//! 375 and 299 ULP off the 1 ULP contract.

use super::{PairBody, pair_cases, spec};
use crate::correctness::EquivalenceKind;
use crate::correctness::cases::{SeedCase, order_case};
use crate::correctness::seed_graphs::packed;
use crate::correctness::{FORWARD_VALUES, VJP_VALUES};
use crate::{
    Fixture, FixtureTensor, OperationContract, TensorIdentity, TensorLayout, ValidationError,
    ViewRecipe,
};

/// Scenario names of the four layouts of one family, in `tail, seed, broadcast, stride` order.
pub(in crate::correctness) const FAMILIES: [(&str, [&str; 4]); 2] = [
    (
        "cancel",
        [
            "cancel_tail",
            "cancel_seed",
            "cancel_broadcast",
            "cancel_stride",
        ],
    ),
    (
        "near_root",
        [
            "near_root_tail",
            "near_root_seed",
            "near_root_broadcast",
            "near_root_stride",
        ],
    ),
];

/// Operands of one family: the 17 tail rows, the 17 all-finite rows, and the broadcast layout's
/// 17 left-hand and 2 right-hand values.
struct Operands {
    tail: [(f32, f32); 17],
    finite: [(f32, f32); 17],
    broadcast_left: [f32; 17],
    broadcast_right: [f32; 2],
}

fn equal_operands() -> Operands {
    let equal = -std::f32::consts::LN_2;
    let neighbor = -0.69316006f32;
    let toward_zero = f32::from_bits(equal.to_bits() - 1);
    let toward_neg = f32::from_bits(equal.to_bits() + 1);
    let tail = [
        (equal, equal),
        (neighbor, neighbor),
        (equal, toward_zero),
        (equal, toward_neg),
        (toward_zero, toward_neg),
        (equal, neighbor),
        (0.0, 0.0),
        (-0.0, -0.0),
        (0.0, -0.0),
        (f32::INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NEG_INFINITY),
        (f32::NAN, 1.0),
        (1.0e4, 0.0),
        (100.0, -100.0),
        (-100.0, -100.0),
        (1.0, 2.0),
        (neighbor, equal),
    ];
    let mut finite = tail;
    finite[9] = (1.0e4, 1.0e4);
    finite[10] = (-1.0e4, 0.0);
    finite[11] = (100.0, 100.0);
    Operands {
        tail,
        finite,
        broadcast_left: finite.map(|row| row.0),
        broadcast_right: [equal, neighbor],
    }
}

/// The f32 pair nearest the root of `exp(larger) + exp(smaller) = 1` at `larger - smaller = gap`.
fn root_pair(gap: f64) -> (f32, f32) {
    let larger = -(1.0 + (-gap).exp()).ln();
    (larger as f32, (larger - gap) as f32)
}

/// `count` representable steps from `value`, away from zero when `value` is negative.
fn step(value: f32, count: i32) -> f32 {
    let bits = i64::from(value.to_bits()) + i64::from(count) * if value < 0.0 { 1 } else { -1 };
    f32::from_bits(bits as u32)
}

fn near_root_operands() -> Operands {
    let mut tail = [(0.0, 0.0); 17];

    let gaps = [
        1.0e-4, 3.0e-4, 1.0e-3, 1.0e-2, 0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0,
    ];
    for (row, gap) in tail.iter_mut().zip(gaps) {
        *row = root_pair(gap);
    }

    // The 9 October review pairs: 448, 375 and 299 ULP from the true result.
    tail[14] = (f32::from_bits(0xbc62_5145), f32::from_bits(0xc089_3fa8));
    tail[15] = (f32::from_bits(0xbe4f_7861), f32::from_bits(0xbfd9_1915));
    tail[16] = (f32::from_bits(0xbef2_10a7), f32::from_bits(0xbf79_e922));
    // Representable neighbors of the gap-one root, and the pair with the smallest result.
    tail[1] = (step(tail[6].0, 1), tail[6].1);
    tail[2] = (tail[6].0, step(tail[6].1, -1));
    tail[3] = (f32::from_bits(0xbf22_73ab), f32::from_bits(0xbf41_5f66));

    // Broadcast: the neighbors of the gap-one root's larger operand against its partner and the
    // partner's next neighbor, so most of the 34 outputs sit within a few ULP of the root.
    let (larger, smaller) = root_pair(1.0);
    let mut broadcast_left = [0.0; 17];
    for (offset, value) in broadcast_left.iter_mut().enumerate() {
        *value = step(larger, offset as i32 - 8);
    }

    Operands {
        tail,
        finite: tail,
        broadcast_left,
        broadcast_right: [smaller, step(smaller, 1)],
    }
}

fn columns(rows: &[(f32, f32); 17]) -> (Vec<f32>, Vec<f32>) {
    let mut left = Vec::with_capacity(17);
    let mut right = Vec::with_capacity(17);
    for (lhs, rhs) in rows {
        left.push(*lhs);
        right.push(*rhs);
    }
    (left, right)
}

pub(in crate::correctness) fn cancellation_cases(
    contract: OperationContract,
    path: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = family_cases((contract, path), FAMILIES[0].1, &equal_operands())?;
    cases.extend(family_cases(
        (contract, path),
        FAMILIES[1].1,
        &near_root_operands(),
    )?);
    Ok(cases)
}

fn family_cases(
    target: (OperationContract, &str),
    names: [&'static str; 4],
    operands: &Operands,
) -> Result<Vec<SeedCase>, ValidationError> {
    let (contract, path) = target;
    let [tail_name, seed_name, broadcast_name, stride_name] = names;
    let (left, right) = columns(&operands.tail);
    let (finite_left, finite_right) = columns(&operands.finite);
    let broadcast_left = operands.broadcast_left;

    let mut cases = pair_cases(
        contract,
        ("logaddexp", path, tail_name),
        PairBody {
            left: (&[17], &left),
            right: (&[17], &right),
            seed: None,
            expected_error: false,
        },
    )?;
    let seed: Vec<f32> = (0..17).map(|index| (index as f32 + 1.0) * 0.25).collect();
    cases.extend(pair_cases(
        contract,
        ("logaddexp", path, seed_name),
        PairBody {
            left: (&[17], &finite_left),
            right: (&[17], &finite_right),
            seed: Some(seed),
            expected_error: false,
        },
    )?);

    let broadcast_seed: Vec<f32> = (0..34).map(|index| (index as f32 + 1.0) * 0.125).collect();
    cases.extend(pair_cases(
        contract,
        ("logaddexp", path, broadcast_name),
        PairBody {
            left: (&[17, 1], &broadcast_left),
            right: (&[1, 2], &operands.broadcast_right),
            seed: Some(broadcast_seed),
            expected_error: false,
        },
    )?);
    cases.extend(strided_case(
        contract,
        (path, stride_name),
        (&finite_left, &finite_right),
    )?);

    Ok(cases)
}

fn strided_case(
    contract: OperationContract,
    names: (&str, &'static str),
    operands: (&[f32], &[f32]),
) -> Result<Vec<SeedCase>, ValidationError> {
    let (path, scenario) = names;
    let fixture = transposed_pair(operands.0, operands.1)?;
    let seed: Vec<f32> = (0..34).map(|index| (index as f32 + 1.0) * 0.25).collect();

    let mut cases = vec![order_case(
        contract,
        ("logaddexp", path, scenario),
        spec(
            &fixture,
            (Vec::new(), 0, None, false),
            (FORWARD_VALUES, EquivalenceKind::Direct),
        ),
    )];
    cases.push(order_case(
        contract,
        ("logaddexp", path, scenario),
        spec(
            &fixture,
            (Vec::new(), 1, Some(seed), false),
            (VJP_VALUES, EquivalenceKind::Direct),
        ),
    ));

    Ok(cases)
}

/// `[17, 2]` storage viewed as `[2, 17]` so the length-17 axis has stride 8.
fn transposed_pair(left: &[f32], right: &[f32]) -> Result<Fixture, ValidationError> {
    let mut left_storage = Vec::with_capacity(34);
    let mut right_storage = Vec::with_capacity(34);
    for index in 0..17 {
        left_storage.push(left[index]);
        left_storage.push(left[index]);
        right_storage.push(right[index]);
        right_storage.push(right[index]);
    }

    let left_base = packed(
        "base-l",
        (&[17, 2], left_storage.as_slice()),
        (true, ViewRecipe::Identity),
    )?;

    let right_base = packed(
        "base-r",
        (&[17, 2], right_storage.as_slice()),
        (true, ViewRecipe::Identity),
    )?;

    Ok(Fixture::new(
        vec![left_base.0, right_base.0],
        vec![transposed("left", "base-l"), transposed("right", "base-r")],
    ))
}

fn transposed(id: &str, base: &str) -> FixtureTensor {
    FixtureTensor::new(
        id,
        TensorLayout {
            shape: vec![2, 17],
            byte_strides: vec![4, 8],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: base.to_string(),
            leaf_id: Some(format!("leaf-{id}")),
            view_recipe: ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        },
    )
}
