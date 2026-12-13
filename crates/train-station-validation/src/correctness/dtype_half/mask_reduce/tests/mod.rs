use std::collections::{BTreeMap, HashSet};

use train_station::Bool;

use super::{DTYPES, FAMILIES, cases, ledger_rows, named, rows};
use crate::ValidationOperation;
use crate::contract::{AllValidation, AnyValidation};
use crate::correctness::{CheckStatus, ComparisonPolicy, ObligationKind, compare_values};
use crate::worker::EncodedTensor;

#[test]
fn every_truth_reduction_cell_has_unique_obligations_and_edge_fixtures() {
    let ledger = ledger_rows();
    let ids: HashSet<_> = ledger.iter().map(|row| row.id()).collect();
    assert_eq!(ids.len(), ledger.len());
    let mut cells = BTreeMap::new();
    for row in ledger
        .iter()
        .filter(|row| row.kind() == ObligationKind::SupportedDomain)
    {
        *cells.entry((row.family(), row.dtype())).or_insert(0) += 1;
    }

    assert_eq!(cells.len(), 2 * 17);
    assert!(cells.values().all(|&count| count == 18));
    assert_eq!(
        ledger
            .iter()
            .filter(|row| row.kind() == ObligationKind::ReferenceGap)
            .count(),
        4
    );

    for &family in FAMILIES {
        for case in cases(family) {
            assert_eq!(case.derivative_order, 0);
            assert!(ids.contains(case.obligation_ids[0].as_str()));
        }
        for &dtype in DTYPES {
            for edge in [
                "special",
                "element_truth",
                "empty",
                "scalar",
                "n10_heap_rank",
                "n10_large_empty_whole",
                "n10_large_empty_axis",
                "tail_33",
                "multi_axis",
                "offset",
                "transposed",
                "expanded",
                "first_decisive",
                "last_decisive",
                "no_decisive",
            ] {
                assert!(named(&format!("mask_truth_{family}_{dtype}_{edge}")).is_some());
            }
        }
    }
}

#[test]
fn exact_truth_flags_match_candidate_values_shapes_dtypes_and_detachment() {
    for row in rows() {
        let inputs = row.fixture.import().unwrap();
        let outputs = if row.family == "all" {
            AllValidation::candidate(&row.options, &inputs)
        } else {
            AnyValidation::candidate(&row.options, &inputs)
        }
        .unwrap();

        assert_eq!(outputs.len(), 1, "{}", row.name);
        let values = if row.dtype == "u8" {
            assert_eq!(outputs[0].dtype().identity().name, "u8");
            outputs[0].to_vec::<u8>().unwrap()
        } else {
            assert_eq!(outputs[0].dtype().identity().name, "bool");
            outputs[0]
                .to_vec::<Bool>()
                .unwrap()
                .iter()
                .map(|value| value.0)
                .collect()
        };

        assert_eq!(values, row.expected.bytes(), "{}", row.name);
        assert_eq!(
            outputs[0]
                .shape()
                .iter()
                .map(|&extent| extent as u64)
                .collect::<Vec<_>>(),
            row.expected.shape(),
            "{}",
            row.name
        );

        assert!(outputs[0].grad().is_none(), "{}", row.name);
        assert!(
            outputs[0].clone().requires_grad(true).is_err(),
            "{}",
            row.name
        );
    }
}

#[test]
fn each_dtype_checker_rejects_a_flipped_truth_byte_and_wrong_shape() {
    for &family in FAMILIES {
        for &dtype in DTYPES {
            let row = named(&format!("mask_truth_{family}_{dtype}_special")).unwrap();
            let expected = std::slice::from_ref(row.expected());
            let accepted = compare_values(expected, expected, ComparisonPolicy::BOOL);
            let mut bytes = row.expected.bytes().to_vec();
            bytes[0] ^= 1;
            let corrupt = [EncodedTensor::new(row.expected.shape().to_vec(), bytes)];
            let rejected = compare_values(&corrupt, expected, ComparisonPolicy::BOOL);

            assert_eq!(accepted.status(), CheckStatus::Pass);
            assert_eq!(rejected.status(), CheckStatus::Fail, "{family}/{dtype}");

            let wrong_shape = [EncodedTensor::new(vec![1], row.expected.bytes().to_vec())];
            assert_eq!(
                compare_values(&wrong_shape, expected, ComparisonPolicy::BOOL).status(),
                CheckStatus::Fail
            );
        }
    }
}

#[test]
fn typed_public_selectors_force_the_preserved_mask_kernel_identities() {
    for &family in FAMILIES {
        let selected = crate::correctness::cases::seed_cases_for(family, true).unwrap();
        let typed: Vec<_> = selected
            .iter()
            .filter(|case| case.scenario.starts_with(super::PREFIX))
            .collect();
        assert_eq!(
            typed
                .iter()
                .filter(|case| case.force_path.is_none())
                .count(),
            cases(family).len()
        );

        for &dtype in DTYPES {
            assert!(
                typed.iter().any(|case| {
                    case.fixture.bases()[0].dtype() == dtype
                        && case
                            .force_path
                            .as_ref()
                            .is_some_and(|(path, _)| path == &format!("{family}_cpu_scalar"))
                }),
                "{family}/{dtype}"
            );
        }

        assert!(
            typed
                .iter()
                .filter_map(|case| case.force_path.as_ref())
                .all(|(path, _)| path.starts_with(&format!("{family}_cpu_")))
        );

        for dtype in ["u16", "u32", "u64"] {
            let row = named(&format!("mask_truth_{family}_{dtype}_special")).unwrap();
            assert!(row.native);
        }
    }
}

#[test]
fn independent_coordinate_fold_keeps_empty_identity_and_multi_axis_output_order() {
    let flags = [
        true, true, false, false, true, false, true, true, true, false, false, true,
    ];
    let all = super::reduce(
        &[2, 3, 2],
        &flags,
        (&train_station::ReduceOptions::new([0, 2], false), true),
    );
    let any = super::reduce(
        &[2, 3, 2],
        &flags,
        (&train_station::ReduceOptions::new([-1, 0], true), false),
    );

    assert_eq!(all.shape(), &[3]);
    assert_eq!(all.bytes(), &[1, 0, 0]);
    assert_eq!(any.shape(), &[1, 3, 1]);
    assert_eq!(any.bytes(), &[1, 1, 1]);

    for family in FAMILIES {
        let row = named(&format!("mask_truth_{family}_f64_empty")).unwrap();
        assert_eq!(row.expected.shape(), &[3]);
        assert_eq!(row.expected.bytes(), &[u8::from(*family == "all"); 3]);
        let zero = named(&format!("mask_truth_{family}_f64_zero_output")).unwrap();
        assert_eq!(zero.expected.shape(), &[0]);
        assert!(zero.expected.bytes().is_empty());
    }
}
