//! Independent plain backward census; no execution or clocks.

use std::collections::BTreeSet;

use crate::benchmark::div_trunc_backward_literal_requests;
use crate::worker::{CaseRequest, TimingScope, TimingTicket};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn shapes(label: &str, count: usize) -> [Vec<usize>; 2] {
    match label {
        "vv" => [vec![count], vec![count]],
        "v1" => [vec![count], vec![1]],
        "1v" => [vec![1], vec![count]],
        "vz" => [vec![count], vec![]],
        "zv" => [vec![], vec![count]],
        "row" => [vec![3, 1], vec![1, count]],
        "column" => [vec![1, count], vec![3, 1]],
        "zz" => [vec![], vec![]],
        "11" => [vec![1], vec![1]],
        "z1" => [vec![], vec![1]],
        "1z" => [vec![1], vec![]],
        _ => panic!("unknown frozen layout"),
    }
}

fn fixture(dtype: &str, label: &str, (count, pattern): (usize, &str)) -> Vec<u8> {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for (slot, shape) in shapes(label, count).into_iter().enumerate() {
        let width = if dtype == "f32" { 4 } else { 8 };
        let mut bytes = Vec::new();
        for index in 0..shape.iter().product::<usize>() {
            let at = index + usize::from(slot == 1 && shape.iter().product::<usize>() == 1) * 3;
            let value = match (pattern, slot) {
                ("varied", 0) => {
                    let numerator = ((at * 37 + 11) % 2001) as i32 - 1000;
                    if numerator == 0 {
                        0.25
                    } else {
                        f64::from(numerator) * 0.125
                    }
                }
                ("varied", _) => 1.0 + ((at * 13 + 5) % 61) as f64 * 0.25,
                ("mixed", 0) => {
                    let magnitude = (((at * 29 + 7) % 997) + 1) as f64 * 0.25;
                    if at / 3 % 2 == 0 {
                        magnitude
                    } else {
                        -magnitude
                    }
                }
                ("mixed", _) => {
                    let magnitude = [0.5, 1.0, 1.5, 3.0, 7.25, 100.0][at % 6];
                    if at % 2 == 0 { magnitude } else { -magnitude }
                }
                _ => panic!("unknown frozen pattern"),
            };
            assert!(value != 0.0 && value.is_finite());
            if dtype == "f32" {
                bytes.extend((value as f32).to_le_bytes());
            } else {
                bytes.extend(value.to_le_bytes());
            }
        }
        let id = if slot == 0 { "left" } else { "right" };
        let mut strides = vec![width as isize; shape.len()];
        for axis in (1..shape.len()).rev() {
            strides[axis - 1] = strides[axis] * shape[axis] as isize;
        }
        bases.push(StorageBase::typed(id, dtype, (shape.clone(), bytes)));
        tensors.push(FixtureTensor::new(
            id,
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id.into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }
    Fixture::new(bases, tensors).encode().unwrap()
}

fn expected() -> Vec<CaseRequest> {
    let mut requests = Vec::new();
    for dtype in ["f32", "f64"] {
        let layouts = [17, 65537]
            .into_iter()
            .flat_map(|count| {
                ["vv", "v1", "1v", "vz", "zv", "row", "column"].map(|label| (label, count))
            })
            .chain([("zz", 1), ("11", 1), ("z1", 1), ("1z", 1)]);
        for (label, count) in layouts {
            for pattern in ["varied", "mixed"] {
                let encoded = fixture(dtype, label, (count, pattern));
                for tracking in [1, 2, 3] {
                    for workers in [1, 4] {
                        let shape = shapes(label, count).map(|shape| {
                            let mut dimensions = [1; 3];
                            for (axis, &dim) in shape.iter().enumerate() {
                                dimensions[axis] = dim as u32;
                            }
                            (shape.len() as u8, dimensions)
                        });
                        requests.push(CaseRequest::new(
                            format!("div_trunc-bwd-{dtype}-{label}-{pattern}-n{count}-t{tracking}-w{workers}"),
                            ("div_trunc", "1.0.0"), (vec![], encoded.clone()),
                        ).with_timing(TimingTicket::new(TimingScope::ForwardBackward, 128, workers).with_tracking(tracking).with_warmup(8).with_shape(shape[0], shape[1])));
                    }
                }
            }
        }
    }
    requests
}

#[test]
fn div_trunc_backward_plain_census_matches_independent_exact_requests() {
    let actual = div_trunc_backward_literal_requests(128, 8);
    let expected = expected();
    assert_eq!(actual.len(), 432);
    for (actual, expected) in actual.iter().zip(&expected) {
        assert!(
            actual == expected,
            "{} differs from independent request",
            actual.case_id()
        );
    }
    let ids: BTreeSet<_> = actual.iter().map(CaseRequest::case_id).collect();
    assert_eq!(ids.len(), 432);
    for (regular, budget) in actual.iter().zip(div_trunc_backward_literal_requests(3, 0)) {
        assert_eq!(regular.case_id(), budget.case_id());
        assert_eq!(regular.fixture(), budget.fixture());
        assert_eq!(budget.timing().unwrap().iterations(), 3);
        assert_eq!(budget.timing().unwrap().warmup(), 0);
    }
}

#[test]
fn div_trunc_backward_plain_census_rejects_id_fixture_and_tracking_faults() {
    let actual = div_trunc_backward_literal_requests(128, 8);
    let mut expected = expected();
    let mut plants = 0;
    for index in [0, 215, 431] {
        let original = expected[index].clone();
        for fault in 0..3 {
            let mut bytes = original.fixture().to_vec();
            if fault == 1 {
                *bytes.last_mut().unwrap() ^= 1;
            }
            let id = if fault == 0 {
                "wrong-id"
            } else {
                original.case_id()
            };
            let ticket = original.timing().unwrap().with_tracking(if fault == 2 {
                0
            } else {
                original.timing().unwrap().tracking()
            });
            expected[index] =
                CaseRequest::new(id, ("div_trunc", "1.0.0"), (vec![], bytes)).with_timing(ticket);
            assert_ne!(actual, expected);
            plants += 1;
        }
        expected[index] = original;
    }
    assert_eq!(plants, 9);
}

#[test]
fn div_trunc_backward_patterns_leave_the_known_forward_zero_unchanged() {
    let old = crate::benchmark::div_trunc_literal_requests(128, 8);
    assert_eq!(old.len(), 96);
    let forward = old
        .iter()
        .find(|request| request.case_id() == "div_trunc-f32-a-n65537-varied-serial")
        .unwrap();
    let forward = Fixture::decode(forward.fixture()).unwrap();
    assert_eq!(
        &forward.bases()[0].bytes()[1541 * 4..1542 * 4],
        &0.0f32.to_le_bytes()
    );
    let backward = div_trunc_backward_literal_requests(128, 8);
    let backward = backward
        .iter()
        .find(|request| request.case_id() == "div_trunc-bwd-f32-vv-varied-n65537-t1-w1")
        .unwrap();
    let backward = Fixture::decode(backward.fixture()).unwrap();
    assert_eq!(
        &backward.bases()[0].bytes()[1541 * 4..1542 * 4],
        &0.25f32.to_le_bytes()
    );
    assert!(
        crate::benchmark::regression_requests()
            .iter()
            .all(|request| !request.case_id().starts_with("div_trunc-bwd"))
    );
}

#[test]
fn div_trunc_backward_finite_panels_refuse_other_scopes_operations_masks_and_views() {
    use crate::benchmark::timing::literal::Literal;

    let item = super::grid().remove(0);
    assert!(Literal::of(&item).is_ok());
    let mut fault = item.clone();
    fault.scope = TimingScope::ForwardWarm;
    assert!(Literal::of(&fault).is_err());
    let mut fault = item.clone();
    fault.operation = "eq";
    assert!(Literal::of(&fault).is_err());
    let mut fault = item.clone();
    fault.tracking = 0;
    assert!(Literal::of(&fault).is_err());
    let mut fault = item.clone();
    fault.literal = fault.literal.map(Literal::transposed);
    assert!(Literal::of(&fault).is_err());
}
