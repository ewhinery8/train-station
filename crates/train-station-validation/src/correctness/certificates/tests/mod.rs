//! Tests of the certificate authority: rule coverage, the pinned catalog, cases that stay
//! uncertified, and the durable inventory.

pub(super) mod followup_tests;

use crate::correctness::certificates::proof::{
    CertificateCase, CertifiedNativeError, GradientSlot, ProofRule, proof,
};
use crate::correctness::certificates::table::BasePoint;
use crate::correctness::certificates::{CertificateAuthority, table};
use crate::correctness::derivatives::encoded_f32;
use crate::worker::GradSlot;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

pub(super) fn fixture(base: f32, exponent: f32, scalar: bool) -> Fixture {
    let mut bases = Vec::new();
    let mut inputs = Vec::new();
    for (index, value) in [base, exponent]
        .into_iter()
        .take(if scalar { 1 } else { 2 })
        .enumerate()
    {
        let name = format!("input-{index}");
        bases.push(StorageBase::new(
            &name,
            vec![1],
            value.to_le_bytes().to_vec(),
        ));
        inputs.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: vec![1],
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

fn classify(
    tuple: (f32, f32, f32),
    pair: (f32, f32),
    scalar: bool,
) -> Option<CertifiedNativeError> {
    let (base, exponent, seed) = tuple;
    let (candidate, reference) = pair;

    let fixture = fixture(base, exponent, scalar);
    fixture.encode().unwrap();

    let attributes = if scalar {
        exponent.to_le_bytes().to_vec()
    } else {
        Vec::new()
    };

    let mut cand = vec![GradSlot::Defined(encoded_f32(vec![1], &[candidate]))];
    let mut refer = vec![GradSlot::Defined(encoded_f32(vec![1], &[reference]))];
    if !scalar {
        cand.push(GradSlot::Unused);
        refer.push(GradSlot::Unused);
    }

    CertificateAuthority::for_tests().classify(
        CertificateCase {
            id: "unit",
            family: if scalar { "pow_scalar" } else { "pow" },
            version: "1.0.0",
            fixture: &fixture,
            attributes: &attributes,
            seed: &[seed],
        },
        (&cand, &refer),
    )
}

#[test]
fn exact_negative_unit_rule_covers_original_exponent_and_seed_domain() {
    for exponent in [
        3.0,
        -3.0,
        33554432.0,
        9007199254740992.0,
        -9007199254740992.0,
        f32::MAX,
    ] {
        for seed in [0.5, -0.25, f32::from_bits(1), f32::MAX] {
            let mathematical = proof(GradientSlot::Base, (-1.0, exponent, seed)).unwrap();
            assert_eq!(mathematical.rule, ProofRule::NegativeUnitBaseInteger);
            let candidate = f32::from_bits(mathematical.rounded);
            let reference = -candidate;

            if crate::correctness::compare::pair_mismatch(
                candidate,
                reference,
                crate::correctness::ComparisonPolicy::F32_IEEE,
            ) {
                for scalar in [false, true] {
                    assert!(
                        classify((-1.0, exponent, seed), (candidate, reference), scalar).is_some()
                    );
                }
            }
        }
    }

    assert!(proof(GradientSlot::Base, (-1.0, 0.0, 1.0)).is_none());
    assert!(proof(GradientSlot::Base, (-1.0, 1.5, 1.0)).is_none());
    assert!(proof(GradientSlot::Base, (-1.0, 33554432.0, f32::NAN)).is_none());
}

#[test]
fn pinned_minsub_catalog_assesses_actual_native_not_archived_bad_bits() {
    let mut minsub = 0usize;
    for &BasePoint {
        base_bits: base,
        exponent_bits: exponent,
        seed_bits: seed,
        rounded_bits: rounded,
        rule,
    } in table::BASE_POINTS
    {
        if rule != ProofRule::MinSub {
            continue;
        }

        minsub += 1;
        let candidate = f32::from_bits(rounded);

        assert!(
            classify(
                (
                    f32::from_bits(base),
                    f32::from_bits(exponent),
                    f32::from_bits(seed)
                ),
                (candidate, -candidate),
                false
            )
            .is_some()
        );
        assert!(
            classify(
                (
                    f32::from_bits(base),
                    f32::from_bits(exponent),
                    f32::from_bits(seed)
                ),
                (candidate, candidate),
                false
            )
            .is_none()
        );
    }

    assert_eq!(minsub, 21);

    let base = f32::from_bits(1);
    let exponent = f32::from_bits(0x3e19_999b);
    let seed = -0.25;

    assert!(
        classify(
            (base, exponent, seed),
            (f32::from_bits(0xfc71_0614), f32::from_bits(0xfc71_0615)),
            false
        )
        .is_none()
    );
    assert!(
        classify(
            (base, exponent, seed),
            (f32::from_bits(0xfc71_0614), f32::from_bits(0xfc71_05fc)),
            false
        )
        .is_some()
    );
}

#[test]
fn changed_tuple_seed_candidate_class_or_three_ulp_are_not_certified() {
    let rounded = 0xcc00_0000;

    for candidate in [
        f32::from_bits(rounded + 3),
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
    ] {
        assert!(classify((-1.0, 33554432.0, 1.0), (candidate, 33554432.0), false).is_none());
    }

    assert!(classify((-2.0, 33554432.0, 1.0), (-33554432.0, 33554432.0), false).is_none());
    assert!(classify((-1.0, 33554432.0, 0.5), (-33554432.0, 33554432.0), false).is_none());
    assert!(
        classify(
            (-1.0, 33554432.0, 1.0),
            (-33554432.0, f32::from_bits(rounded + 1)),
            false
        )
        .is_none()
    );
}

#[test]
fn small_reference_error_inside_unchanged_raw_policy_is_no_exception() {
    assert!(
        classify(
            (2.0, -160.0, f32::MAX),
            (f32::from_bits(0xb29f_ffff), -0.0),
            false
        )
        .is_none()
    );
    assert!(classify((2e38, 2.0, 0.5), (f32::INFINITY, 2e38), false).is_none());
}

#[test]
fn exponent_slots_and_aggregate_shapes_remain_uncertified() {
    let mut fixture = fixture(-1.0, 33554432.0, false);
    let mut inputs = fixture.tensors().to_vec();
    let old = &inputs[1];

    inputs[1] = FixtureTensor::new(
        old.name(),
        TensorLayout {
            shape: old.shape().to_vec(),
            byte_strides: old.byte_strides().to_vec(),
            byte_offset: old.byte_offset(),
        },
        TensorIdentity {
            base_id: old.base_id().to_string(),
            leaf_id: Some("exponent-leaf".to_string()),
            view_recipe: ViewRecipe::Identity,
        },
    );

    fixture = Fixture::new(fixture.bases().to_vec(), inputs);

    let candidate = [
        GradSlot::Defined(encoded_f32(vec![1], &[-33554432.0])),
        GradSlot::Defined(encoded_f32(vec![1], &[1.0])),
    ];
    let reference = [
        GradSlot::Defined(encoded_f32(vec![1], &[33554432.0])),
        GradSlot::Defined(encoded_f32(vec![1], &[9.0])),
    ];

    assert!(
        CertificateAuthority::for_tests()
            .classify(
                CertificateCase {
                    id: "slot",
                    family: "pow",
                    version: "1.0.0",
                    fixture: &fixture,
                    attributes: &[],
                    seed: &[1.0]
                },
                (&candidate, &reference)
            )
            .is_none()
    );

    let mut inputs = fixture.tensors().to_vec();
    inputs[0] = FixtureTensor::new(
        "expanded",
        TensorLayout {
            shape: vec![2],
            byte_strides: vec![0],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input-0".to_string(),
            leaf_id: Some("base-leaf".to_string()),
            view_recipe: ViewRecipe::Expand { shape: vec![2] },
        },
    );
    let expanded = Fixture::new(fixture.bases().to_vec(), inputs);
    assert!(
        CertificateAuthority::for_tests()
            .classify(
                CertificateCase {
                    id: "expanded",
                    family: "pow",
                    version: "1.0.0",
                    fixture: &expanded,
                    attributes: &[],
                    seed: &[1.0, 1.0]
                },
                (&candidate, &reference)
            )
            .is_none()
    );
}

mod artifacts;

#[test]
fn typed_acceptance_reconciles_obligations_without_rewriting_raw_status() {
    use crate::correctness::{
        CheckKind, CheckStatus, LedgerRow, ObligationKind, ObservedCheck, ReferenceNote, reconcile,
    };

    let certified = classify((-1.0, 33554432.0, 1.0), (-33554432.0, 33554432.0), false)
        .unwrap()
        .acceptance();
    let row = LedgerRow::new(
        ("pow", 1, "pow_cpu_scalar", "contiguous"),
        ObligationKind::SupportedDomain,
        (ReferenceNote::Available, &[CheckKind::Vjp]),
    );

    let accepted = ObservedCheck {
        kind: CheckKind::Vjp,
        status: CheckStatus::Fail,
        allowance: None,
        certified: Some(certified),
    };

    let counts = reconcile(&[&row], &[vec![accepted]]).unwrap();
    assert!(counts.validated_supported_domain());
    assert_eq!(counts.certified_native_errors(), 1);
    assert_eq!(accepted.status, CheckStatus::Fail);

    for mutation in [
        ObservedCheck {
            certified: None,
            ..accepted
        },
        ObservedCheck {
            kind: CheckKind::GradientState,
            ..accepted
        },
    ] {
        let ledger = LedgerRow::new(
            ("pow", 1, "pow_cpu_scalar", "contiguous"),
            ObligationKind::SupportedDomain,
            (
                ReferenceNote::Available,
                if mutation.kind == CheckKind::Vjp {
                    &[CheckKind::Vjp]
                } else {
                    &[CheckKind::GradientState]
                },
            ),
        );
        assert!(
            !reconcile(&[&ledger], &[vec![mutation]])
                .unwrap()
                .validated_supported_domain()
        );
    }

    let uncertified = ObservedCheck {
        certified: None,
        ..accepted
    };
    assert!(
        !reconcile(&[&row], &[vec![accepted, uncertified]])
            .unwrap()
            .validated_supported_domain()
    );
}

#[test]
fn durable_inventory_matches_reviewed_catalog_without_ephemeral_inputs() {
    let value = crate::report::parse_json(super::authority::BASE_INVENTORY).unwrap();
    let inventory = value.as_object().unwrap();
    let points = inventory.get("points").unwrap().as_array().unwrap();
    assert_eq!(points.len(), table::BASE_POINTS.len());

    for &BasePoint {
        base_bits: base,
        exponent_bits: exponent,
        seed_bits: seed,
        rounded_bits: rounded,
        rule,
    } in table::BASE_POINTS
    {
        let point = points
            .iter()
            .find_map(|value| {
                let point = value.as_object()?;
                let text = |key| point.get(key)?.as_str();
                (text("base_bits") == Some(format!("{base:08x}").as_str())
                    && text("exponent_bits") == Some(format!("{exponent:08x}").as_str())
                    && text("seed_bits") == Some(format!("{seed:08x}").as_str()))
                .then_some(point)
            })
            .expect("catalog tuple has reviewed authority");

        assert_eq!(
            point.get("certified_rn_bits").unwrap().as_str(),
            Some(format!("{rounded:08x}").as_str())
        );
        assert_eq!(
            point.get("proof_rule").unwrap().as_str(),
            Some(rule.as_str())
        );
        assert_eq!(
            point.get("strict_midpoint_separation"),
            Some(&crate::report::JsonValue::Bool(true))
        );
    }
}
