use std::collections::{BTreeMap, HashSet};

use train_station::Bool;

use super::{DTYPES, FAMILIES, cases, ledger_rows, named, rows};
use crate::ValidationOperation;
use crate::contract::{LogicalAndValidation, LogicalNotValidation, LogicalOrValidation};
use crate::correctness::{CheckStatus, ComparisonPolicy, ObligationKind, compare_values};
use crate::worker::EncodedTensor;

#[test]
fn each_cell_and_ordered_pair_has_unique_obligations_and_edge_fixtures() {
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

    assert_eq!(cells.len(), 3 * 17);
    assert!(cells.values().all(|&count| count >= 7));
    assert_eq!(
        ledger
            .iter()
            .filter(|row| row.kind() == ObligationKind::ReferenceGap)
            .count(),
        15
    );
    assert_eq!(rows().len(), 3 * 17 * 7 + 2 * 17 * 16);

    for &family in FAMILIES {
        for &dtype in DTYPES {
            for edge in [
                "special",
                "empty",
                "scalar",
                "tail_33",
                "offset",
                "transposed",
                "expanded",
            ] {
                assert!(named(&format!("logical_truth_{family}_{dtype}_{edge}")).is_some());
            }
            if family == "logical_not" {
                continue;
            }
            for &right in DTYPES {
                if right != dtype {
                    assert!(
                        named(&format!("logical_truth_{family}_{dtype}_mixed_{right}")).is_some()
                    );
                }
            }
        }
        for case in cases(family) {
            assert_eq!(case.derivative_order, 0);
            assert!(ids.contains(case.obligation_ids[0].as_str()));
        }
    }
}

#[test]
fn exact_expectations_accept_candidate_views_and_mixed_storage_without_gradients() {
    for row in rows() {
        let inputs = row.fixture.import().unwrap();
        let outputs = match row.family {
            "logical_and" => LogicalAndValidation::candidate(&(), &inputs),
            "logical_or" => LogicalOrValidation::candidate(&(), &inputs),
            "logical_not" => LogicalNotValidation::candidate(&(), &inputs),
            _ => unreachable!(),
        }
        .unwrap();

        assert_eq!(outputs.len(), 1, "{}", row.name);
        let values: Vec<u8> = outputs[0]
            .to_vec::<Bool>()
            .unwrap()
            .iter()
            .map(|value| value.0)
            .collect();
        assert_eq!(values, row.expected.bytes(), "{}", row.name);
        assert_eq!(
            outputs[0]
                .shape()
                .iter()
                .map(|&axis| axis as u64)
                .collect::<Vec<_>>(),
            row.expected.shape()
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
fn every_dtype_family_checker_rejects_a_flipped_truth_flag() {
    for &family in FAMILIES {
        for &dtype in DTYPES {
            let row = named(&format!("logical_truth_{family}_{dtype}_special")).unwrap();
            let expected = std::slice::from_ref(row.expected());
            let accepted = compare_values(expected, expected, ComparisonPolicy::BOOL);
            let mut bytes = row.expected.bytes().to_vec();
            bytes[0] ^= 1;
            let corrupted = [EncodedTensor::new(row.expected.shape().to_vec(), bytes)];
            let rejected = compare_values(&corrupted, expected, ComparisonPolicy::BOOL);

            assert_eq!(accepted.status(), CheckStatus::Pass);
            assert_eq!(rejected.status(), CheckStatus::Fail, "{family}/{dtype}");
        }
    }
}

#[test]
fn exact_pool_preserves_zero_subnormal_imaginary_and_128_bit_truth() {
    for dtype in ["i128", "u128"] {
        let pool = super::operand::pool(dtype);
        assert_eq!(pool[0], (vec![0; 16], false));
        assert_eq!(pool[2].0[15], 0x80);
        assert_eq!(&pool[2].0[..15], &[0; 15]);
        assert!(pool[2].1);
    }
    for dtype in ["f16", "bf16", "f32", "f64"] {
        let pool = super::operand::pool(dtype);
        assert!(!pool[0].1);
        assert!(!pool[1].1);
        assert_eq!(pool[2].0[0], 1);
        assert!(pool[2].1);
        assert!(pool.last().unwrap().1);
    }
    for dtype in ["c64", "c128"] {
        let pool = super::operand::pool(dtype);
        assert!(!pool[0].1);
        assert!(!pool[1].1);
        assert!(pool[2].1); // Real zero, imaginary minimum subnormal.
        assert!(!pool[6].1); // Real -0, imaginary +0.
        assert!(pool[5].1); // Real zero, imaginary NaN.
    }
}

#[test]
fn catalog_and_public_selectors_keep_truth_paths_separate_from_bool_isa_paths() {
    let runtime = train_station::default_runtime().unwrap();
    for &family in FAMILIES {
        let truth_path = format!("{family}_truth_cpu");
        assert!(
            runtime
                .catalog()
                .kernels()
                .iter()
                .any(|kernel| kernel.identity().name == truth_path)
        );

        let forced = crate::correctness::cases::registered_kernel_paths(family).unwrap();
        assert!(forced.iter().all(|path| path.name != truth_path));

        let selected = crate::correctness::cases::seed_cases_for(family, true).unwrap();
        let typed: Vec<_> = selected
            .iter()
            .filter(|case| case.scenario.starts_with(super::PREFIX))
            .collect();

        assert_eq!(typed.len(), cases(family).len());
        assert!(typed.iter().all(|case| case.force_path.is_none()));
        assert!(
            selected
                .iter()
                .any(|case| !case.scenario.starts_with(super::PREFIX) && case.force_path.is_some())
        );
    }
}
