use crate::correctness::construction as super_construction;

use super_construction::EncodedTensor;

#[test]
fn typed_constants_have_complete_unique_cells_and_reject_wrong_bytes() {
    let scenarios = super_construction::constant_scenarios();
    assert_eq!(scenarios.len(), 375);
    let ids: std::collections::HashSet<_> = scenarios
        .iter()
        .map(|scenario| scenario.row().id().to_owned())
        .collect();
    assert_eq!(ids.len(), scenarios.len());

    for scenario in scenarios {
        let honest = scenario.expected();
        assert!(scenario.judge(&honest));

        if scenario.count != 0 {
            let mut bytes = honest.bytes().to_vec();
            bytes[0] ^= 0x40;
            assert!(!scenario.judge(&EncodedTensor::new(honest.shape().to_vec(), bytes)));
        }

        assert!(!scenario.judge(&EncodedTensor::new(vec![99], honest.bytes().to_vec())));

        if scenario.gradient {
            let gradient = scenario.expected_gradient();
            assert!(gradient.bytes().iter().all(|&byte| byte == 0));
        }
    }
}

#[test]
fn required_constructor_rows_are_exactly_the_seed_population() {
    let ledger = crate::correctness::shipping_ledger();
    for family in super_construction::FAMILIES {
        let required: std::collections::HashSet<_> = ledger
            .required()
            .filter(|row| row.family() == *family)
            .map(|row| row.id().to_string())
            .collect();
        let mut seeded: std::collections::HashSet<_> = super_construction::cases(family)
            .unwrap()
            .into_iter()
            .flat_map(|case| case.obligation_ids)
            .collect();
        assert_eq!(seeded.len(), 5);

        let (typed, expected) = match *family {
            "arange" => (crate::correctness::arange_typed::cases(), 56),
            "linspace" => (crate::correctness::linspace_typed::cases(), 37),
            "uniform" => (crate::correctness::uniform_typed::cases(), 48),
            "normal" => (crate::correctness::normal_typed::cases(), 72),
            // 58 I64 cells, 77 other integer cells, four real cells and six Bool cells.
            "randint" => (crate::correctness::randint_typed::cases(), 145),
            // 44 I64 cells and 8 I32 cells.
            "randperm" => (crate::correctness::randperm_typed::cases(), 59),
            _ => (vec![], 0),
        };

        assert_eq!(typed.len(), expected, "{family} typed population");
        seeded.extend(typed.into_iter().flat_map(|case| case.obligation_ids));

        let (real, real_count) = match *family {
            "linspace" => (crate::correctness::real_construction::cases("linspace"), 18),
            "uniform" => (crate::correctness::real_construction::cases("uniform"), 24),
            "normal" => (crate::correctness::real_construction::cases("normal"), 24),
            _ => (vec![], 0),
        };

        assert_eq!(real.len(), real_count);
        seeded.extend(real.into_iter().flat_map(|case| case.obligation_ids));

        let extended_count = if *family == "linspace" {
            let extended = crate::correctness::linspace_extended::cases();
            assert_eq!(extended.len(), 70);
            seeded.extend(extended.into_iter().flat_map(|case| case.obligation_ids));
            70
        } else {
            0
        };

        let complex_count = if matches!(*family, "uniform" | "normal") {
            let complex = crate::correctness::complex_sampler::cases(family);
            assert_eq!(complex.len(), 12);
            seeded.extend(complex.into_iter().flat_map(|case| case.obligation_ids));
            12
        } else {
            0
        };

        assert_eq!(required, seeded);
        assert_eq!(
            required.len(),
            5 + expected + real_count + extended_count + complex_count
        );

        let selected: std::collections::HashSet<_> =
            crate::correctness::seed_cases_for(family, false)
                .unwrap()
                .into_iter()
                .flat_map(|case| case.obligation_ids)
                .collect();
        assert_eq!(required, selected, "{family} CLI seed selection");
    }
}
