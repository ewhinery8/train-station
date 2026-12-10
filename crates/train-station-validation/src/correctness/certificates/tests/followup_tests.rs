//! Tests of the supplemental follow-up points: exact slot, tuple, class and two-ulp binding, and
//! the durable inventory.

use crate::correctness::certificates::followup::FollowupPoint;
use crate::correctness::certificates::proof::{CertificateCase, GradientSlot};
use crate::correctness::certificates::{CertificateAuthority, authority, followup, tests};
use crate::correctness::derivatives::encoded_f32;
use crate::worker::GradSlot;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn slot_fixture(target: GradientSlot, tuple: (f32, f32, f32)) -> Fixture {
    let old = tests::fixture(tuple.0, tuple.1, false);
    let inputs = old
        .tensors()
        .iter()
        .enumerate()
        .map(|(index, input)| {
            FixtureTensor::new(
                input.name(),
                TensorLayout {
                    shape: input.shape().to_vec(),
                    byte_strides: input.byte_strides().to_vec(),
                    byte_offset: input.byte_offset(),
                },
                TensorIdentity {
                    base_id: input.base_id().to_string(),
                    leaf_id: (index == target.index()).then(|| "requested-leaf".to_string()),
                    view_recipe: input.view_recipe().clone(),
                },
            )
        })
        .collect();
    Fixture::new(old.bases().to_vec(), inputs)
}

fn certify(target: GradientSlot, tuple: (f32, f32, f32), pair: (f32, f32)) -> bool {
    let fixture = slot_fixture(target, tuple);
    let mut candidate = vec![GradSlot::Unused; 2];
    let mut reference = candidate.clone();
    candidate[target.index()] = GradSlot::Defined(encoded_f32(vec![1], &[pair.0]));
    reference[target.index()] = GradSlot::Defined(encoded_f32(vec![1], &[pair.1]));

    CertificateAuthority::for_tests()
        .classify(
            CertificateCase {
                id: "supplemental",
                family: "pow",
                version: "1.0.0",
                fixture: &fixture,
                attributes: &[],
                seed: &[tuple.2],
            },
            (&candidate, &reference),
        )
        .is_some()
}

#[test]
fn supplemental_points_bind_exact_slot_tuple_class_and_two_ulp() {
    for &FollowupPoint {
        slot,
        base_bits: base,
        exponent_bits: exponent,
        seed_bits: seed,
        rounded_bits: rounded,
        ..
    } in followup::FOLLOWUP_POINTS
    {
        let tuple = (
            f32::from_bits(base),
            f32::from_bits(exponent),
            f32::from_bits(seed),
        );
        let candidate = f32::from_bits(rounded);
        let reference = if candidate.is_infinite() {
            f32::NAN
        } else if slot == GradientSlot::Exponent {
            f32::INFINITY.copysign(candidate)
        } else {
            f32::from_bits(0xd070_0001)
        };

        assert!(certify(slot, tuple, (candidate, reference)));
        assert!(!certify(
            slot,
            tuple,
            (f32::from_bits(rounded + 3), reference)
        ));
        assert!(!certify(slot, tuple, (-candidate, reference)));

        let wrong = if slot == GradientSlot::Base {
            GradientSlot::Exponent
        } else {
            GradientSlot::Base
        };
        assert!(!certify(wrong, tuple, (candidate, reference)));
        assert!(!certify(
            slot,
            (tuple.0, tuple.1, 0.5),
            (candidate, reference)
        ));
        assert!(!certify(slot, tuple, (candidate, candidate)));
    }
}

fn mixed_fixture() -> Fixture {
    let mut bases = Vec::new();
    let mut inputs = Vec::new();

    for (index, bits) in [0x3e80_0000u32, 0xc170_0001].into_iter().enumerate() {
        let name = format!("input-{index}");
        bases.push(StorageBase::new(
            &name,
            vec![2],
            [bits.to_le_bytes(); 2].concat(),
        ));
        inputs.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: vec![2],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: (index == 0).then(|| "base-leaf".to_string()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }

    Fixture::new(bases, inputs)
}

#[test]
fn reviewed_seed_one_and_quarter_must_both_certify_the_same_row() {
    let fixture = mixed_fixture();
    let candidate = [
        GradSlot::Defined(encoded_f32(
            vec![2],
            &[f32::from_bits(0xd170_0016), f32::from_bits(0xd070_0016)],
        )),
        GradSlot::Unused,
    ];
    let reference = [
        GradSlot::Defined(encoded_f32(
            vec![2],
            &[f32::from_bits(0xd170_0001), f32::from_bits(0xd070_0001)],
        )),
        GradSlot::Unused,
    ];
    let authority = CertificateAuthority::for_tests();
    let classify = |seed: &[f32]| {
        authority.classify(
            CertificateCase {
                id: "mixed",
                family: "pow",
                version: "1.0.0",
                fixture: &fixture,
                attributes: &[],
                seed,
            },
            (&candidate, &reference),
        )
    };

    let certificate = classify(&[1.0, 0.25]).unwrap();
    assert_eq!(certificate.lanes.len(), 2);
    assert!(classify(&[1.0, 0.5]).is_none());
}

#[test]
fn supplemental_inventory_and_program_are_durable_and_tampering_blocks() {
    let value = crate::report::parse_json(authority::FOLLOWUP_INVENTORY).unwrap();
    let points = value
        .as_object()
        .unwrap()
        .get("points")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(points.len(), followup::FOLLOWUP_POINTS.len());

    for &FollowupPoint {
        slot,
        base_bits: base,
        exponent_bits: exponent,
        seed_bits: seed,
        rounded_bits: rounded,
        rule,
    } in followup::FOLLOWUP_POINTS
    {
        let matches = points
            .iter()
            .filter(|value| {
                let point = value.as_object().unwrap();
                let text = |key| point.get(key).unwrap().as_str().unwrap();
                text("base_bits") == format!("{base:08x}")
                    && text("exponent_bits") == format!("{exponent:08x}")
                    && text("seed_bits") == format!("{seed:08x}")
                    && text("certified_rn_bits") == format!("{rounded:08x}")
                    && text("proof_rule") == rule.as_str()
                    && text("basis") == rule.basis().as_str()
                    && point
                        .get("gradient_slot")
                        .unwrap()
                        .as_number()
                        .unwrap()
                        .as_integer()
                        == Some(slot.index() as i64)
            })
            .count();

        assert_eq!(matches, 1);
    }

    let root = std::env::temp_dir().join(format!("train-station-followup-{}", std::process::id()));
    for proof in &authority::PROOFS[1..] {
        CertificateAuthority::capture(&root).unwrap();
        let path = root.join("certificates/proofs").join(proof.name);
        std::fs::write(&path, b"tampered").unwrap();
        assert!(CertificateAuthority::from_run(&root).is_err());
        std::fs::remove_file(path).unwrap();
        assert!(CertificateAuthority::from_run(&root).is_err());
    }

    std::fs::remove_dir_all(root).unwrap();
}
