use super::*;
use train_station::{BackwardOptions, Tensor};

fn actual(scenario: Scenario) -> (EncodedTensor, Vec<GradSlot>) {
    let inputs = scenario.fixture().import().unwrap();
    let output = inputs[0].pow(&inputs[1]).unwrap();

    let bytes = if scenario.dtype() == "f32" {
        output
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect()
    } else {
        output
            .to_vec::<f64>()
            .unwrap()
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect()
    };

    let encoded = EncodedTensor::new(scenario.output_shape(), bytes);

    let grads = if scenario.gradient {
        let seed = scenario.seed();
        let tensor = if scenario.dtype() == "f64" {
            Tensor::from_iter(decode("f64", seed.bytes()), output.shape()).unwrap()
        } else {
            Tensor::from_iter(
                decode("f32", seed.bytes())
                    .into_iter()
                    .map(|value| value as f32)
                    .collect::<Vec<_>>(),
                output.shape(),
            )
            .unwrap()
        };

        output
            .backward_with(BackwardOptions::new().with_seed(tensor))
            .unwrap();

        inputs
            .iter()
            .enumerate()
            .map(|(slot, input)| {
                let Some(gradient) = input.grad() else {
                    return GradSlot::Unused;
                };

                let values = if scenario.dtypes[slot] == "f32" {
                    gradient
                        .to_vec::<f32>()
                        .unwrap()
                        .into_iter()
                        .map(f64::from)
                        .collect::<Vec<_>>()
                } else {
                    gradient.to_vec::<f64>().unwrap()
                };

                GradSlot::Defined(EncodedTensor::new(
                    gradient
                        .shape()
                        .iter()
                        .map(|&extent| extent as u64)
                        .collect(),
                    encode(scenario.dtypes[slot], &values),
                ))
            })
            .collect()
    } else {
        Vec::new()
    };

    (encoded, grads)
}

#[test]
fn mixed_pow_witnesses_bind_their_typed_ledger_cells_and_cover_edges() {
    let ledger = crate::correctness::shipping_ledger();
    let cases = crate::correctness::seed_cases_for("pow", true).unwrap();
    for scenario in scenarios() {
        let case = scenario.case();
        assert!(
            cases
                .iter()
                .any(|candidate| candidate.case_id == case.case_id)
        );
        assert!(
            ledger
                .rows()
                .iter()
                .any(|row| case.obligation_ids.contains(&row.id().to_string()))
        );

        let row = scenario.row();
        assert_eq!(case.family, row.family());
        assert_eq!(case.path, row.path());
        assert_eq!(case.scenario, row.scenario());
        assert_eq!(scenario.dtype(), row.dtype());
        assert_eq!(case.derivative_order, row.derivative_order());
        assert!(case.force_path.is_none());
        assert_eq!(case.fixture.bases()[0].dtype(), scenario.dtypes[0]);
        assert_eq!(case.fixture.bases()[1].dtype(), scenario.dtypes[1]);
    }
}

#[test]
fn mixed_pow_matches_independent_promoted_targets_and_cast_adjoints() {
    for scenario in scenarios() {
        // Offset leaf adjoints are checked by isolated native execution, whose
        // output slots name storage leaves rather than the sliced input handles.
        if scenario.gradient && scenario.layout == "offset" {
            continue;
        }

        let (output, gradients) = actual(scenario);
        assert!(scenario.output_valid(&output), "{}", scenario.name());

        if scenario.gradient {
            assert!(scenario.gradients_valid(&gradients), "{}", scenario.name());
        }
    }
}

#[test]
fn mixed_pow_oracles_reject_value_gradient_and_width_faults() {
    for scenario in scenarios()
        .into_iter()
        .filter(|scenario| scenario.layout == "broadcast")
    {
        let (mut output, mut gradients) = actual(scenario);
        output = EncodedTensor::new(
            output.shape().to_vec(),
            encode(scenario.dtype(), &[99.0; 6]),
        );
        assert!(!scenario.output_valid(&output));

        let wrong_width = if scenario.dtype() == "f32" {
            "f64"
        } else {
            "f32"
        };
        assert!(!scenario.output_valid(&EncodedTensor::new(
            scenario.output_shape(),
            encode(wrong_width, &[1.0; 6])
        )));

        if scenario.gradient {
            let slot = scenario
                .dtypes
                .iter()
                .position(|dtype| dtype.starts_with('f'))
                .unwrap();
            let GradSlot::Defined(gradient) = &gradients[slot] else {
                panic!("tracked slot")
            };

            gradients[slot] = GradSlot::Defined(EncodedTensor::new(
                gradient.shape().to_vec(),
                encode(
                    scenario.dtypes[slot],
                    &vec![99.0; gradient.shape().iter().product::<u64>() as usize],
                ),
            ));

            assert!(!scenario.gradients_valid(&gradients));
        }
    }
}

#[test]
fn mixed_pow_path_is_separate_from_matching_dtype_forced_paths() {
    for paths in [
        crate::correctness::cases_catalog::registered_kernel_paths("pow").unwrap(),
        crate::correctness::cases_catalog::registered_float_paths("pow").unwrap(),
    ] {
        assert!(!paths.is_empty());
        assert!(
            paths
                .iter()
                .all(|path| path.name != "pow_mixed_cpu_portable")
        );
    }
}
