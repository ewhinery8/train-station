//! Whole-profile and source-binding controls for the independently proved native schedules.

use super::{candidate, dtypes, typed_oracle};
use crate::correctness::SeedCase;
use crate::worker::{EncodedTensor, GradSlot};

fn cases() -> Vec<SeedCase> {
    ["conv1d", "conv2d"]
        .into_iter()
        .flat_map(|family| crate::correctness::conv::source_cases(family).unwrap())
        .filter(typed_oracle::native_expected_normalization)
        .collect()
}

fn replace(case: &SeedCase, gradients: &mut [GradSlot], (ordinal, values): (usize, &[f64])) {
    let GradSlot::Defined(original) = &gradients[ordinal] else {
        panic!("tracked gradient")
    };
    gradients[ordinal] = GradSlot::Defined(EncodedTensor::new(
        original.shape().to_vec(),
        dtypes::encode(crate::correctness::conv::dtype(case), values),
    ));
}

#[test]
fn every_scoped_native_profile_keeps_candidate_bounds_and_rejects_faults_and_hybrids() {
    let cases = cases();
    assert_eq!(cases.len(), 36);
    assert_eq!(
        cases
            .iter()
            .filter(|case| typed_oracle::native_layout_divergence(case))
            .count(),
        33
    );

    let mut hybrids_checked = 0;
    let mut weights_checked = 0;

    for case in &cases {
        let targets = typed_oracle::targets(case).unwrap();
        let (_, canonical) = candidate(case, &targets);

        assert!(
            typed_oracle::gradients_accept(case, &canonical, &targets),
            "{} candidate",
            case.case_id
        );
        assert!(
            typed_oracle::native_gradients_accept(case, &canonical, &targets),
            "{} original acceptance",
            case.case_id
        );

        let forms = typed_oracle::native_forms(case, 0).unwrap();
        let weight = typed_oracle::native_forms(case, 1);
        weights_checked += usize::from(weight.is_some());

        let native: [Vec<GradSlot>; 2] = std::array::from_fn(|form| {
            let mut native = canonical.clone();
            replace(case, &mut native, (0, &forms[form]));
            if let Some(weight) = &weight {
                replace(case, &mut native, (1, &weight[0]));
            }
            assert!(
                typed_oracle::native_gradients_accept(case, &native, &targets),
                "{} form{form}",
                case.case_id
            );
            native
        });

        check_faults(case, &native[0], &targets);

        let differences: Vec<_> = forms[0]
            .iter()
            .zip(&forms[1])
            .enumerate()
            .filter(|(_, (left, right))| !(left.is_nan() && right.is_nan()) && left != right)
            .map(|(index, _)| index)
            .collect();

        if differences.len() > 1 {
            let mut mixed = forms[0].clone();
            mixed[differences[0]] = forms[1][differences[0]];
            let mut fault = native[0].clone();
            replace(case, &mut fault, (0, &mixed));
            // The rejection must come from this mixed input profile, rather
            // than a separately modeled weight publication on the same case.
            let mut mathematical_fault = canonical.clone();
            replace(case, &mut mathematical_fault, (0, &mixed));

            if !typed_oracle::gradients_accept(case, &mathematical_fault, &targets) {
                assert!(
                    !typed_oracle::native_gradients_accept(case, &fault, &targets),
                    "{} hybrid",
                    case.case_id
                );
                hybrids_checked += 1;
            }
        }
    }

    assert_eq!(weights_checked, 2);
    assert!(hybrids_checked > 0);
}

#[test]
fn native_source_specs_reject_mutation_and_allow_only_the_existing_forced_alias_shape() {
    let cases = cases();
    assert_eq!(cases.len(), 36);

    for case in cases {
        let rejected = |changed: &SeedCase| {
            assert!(
                !typed_oracle::native_expected_normalization(changed),
                "{} source mutation",
                case.case_id
            )
        };

        let mut changed = case.clone();
        changed.seed.as_mut().unwrap()[0] =
            f32::from_bits(changed.seed.as_ref().unwrap()[0].to_bits() ^ 1);
        rejected(&changed);
        changed = case.clone();
        changed.attributes[0] ^= 1;
        rejected(&changed);
        changed = case.clone();
        changed.derivative_order = 0;
        rejected(&changed);
        changed = case.clone();
        changed.scenario.push_str("_foreign");
        rejected(&changed);
        changed = case.clone();
        changed.family.push_str("_foreign");
        rejected(&changed);
        changed = case.clone();
        changed.path.push_str("_foreign");
        rejected(&changed);
        changed = case.clone();
        changed.case_id.push_str("_foreign");
        rejected(&changed);
        changed = case.clone();
        changed.checks.pop();
        rejected(&changed);
        changed = case.clone();
        changed.expected_error = true;
        rejected(&changed);
        changed = case.clone();
        changed.contract = crate::OperationContract::new("foreign", "0.0.0");
        rejected(&changed);
        changed = case.clone();
        let mut bases = changed.fixture.bases().to_vec();
        let mut bytes = bases[0].bytes().to_vec();
        bytes[0] ^= 1;
        bases[0] = crate::StorageBase::typed(
            bases[0].id(),
            bases[0].dtype(),
            (bases[0].shape().to_vec(), bytes),
        );
        changed.fixture = crate::Fixture::new(bases, changed.fixture.tensors().to_vec());
        rejected(&changed);
        changed = case.clone();
        changed.force_path = Some(("foreign-path".into(), "1".into()));
        changed.case_id = format!("{}-foreign-path-1", case.case_id);
        rejected(&changed);

        let path = crate::correctness::cases_catalog::registered_float_paths(&case.family)
            .unwrap()
            .into_iter()
            .find(|path| path.feature.is_none())
            .unwrap();
        changed = case.clone();
        changed.force_path = Some((path.name.clone(), path.version.clone()));
        rejected(&changed);

        changed.case_id = format!("{}-{}-{}", case.case_id, path.name, path.version);
        changed.checks.push(crate::correctness::CheckKind::Dispatch);
        assert!(typed_oracle::native_expected_normalization(&changed));
        changed.checks.push(crate::correctness::CheckKind::Dispatch);
        rejected(&changed);
    }
}

fn check_faults(case: &SeedCase, native: &[GradSlot], targets: &typed_oracle::Targets) {
    for ordinal in 0..native.len() {
        let GradSlot::Defined(tensor) = &native[ordinal] else {
            continue;
        };

        let dtype = crate::correctness::conv::dtype(case);
        let mut values = dtypes::decode(dtype, tensor.bytes());
        values[0] = 64.0;
        let mut fault = native.to_vec();
        replace(case, &mut fault, (ordinal, &values));
        assert!(!typed_oracle::gradients_accept(case, &fault, targets));
        assert!(
            !typed_oracle::native_gradients_accept(case, &fault, targets),
            "{} slot{ordinal} value",
            case.case_id
        );

        fault[ordinal] = GradSlot::Unused;
        assert!(
            !typed_oracle::native_gradients_accept(case, &fault, targets),
            "{} slot{ordinal} absent",
            case.case_id
        );

        fault[ordinal] = GradSlot::Defined(EncodedTensor::new(vec![999], tensor.bytes().to_vec()));
        assert!(
            !typed_oracle::native_gradients_accept(case, &fault, targets),
            "{} slot{ordinal} shape",
            case.case_id
        );

        fault[ordinal] = GradSlot::Defined(EncodedTensor::new(tensor.shape().to_vec(), vec![0; 3]));
        assert!(
            !typed_oracle::native_gradients_accept(case, &fault, targets),
            "{} slot{ordinal} width",
            case.case_id
        );
    }
}

#[test]
fn batch_weight_beta_one_publishes_after_adding_the_exact_batch_dot() {
    // Independently summed source-fixture products. The second GEMM has beta=1:
    // its exact dot and the previous stored weight are added before publication.
    for (identity, lane, first, second, expected, extra_store) in [
        (
            "bf16-conv1d-stride_dilation_padding-1",
            24,
            -39.0 / 128.0,
            -273.0 / 256.0,
            -11.0 / 8.0,
            -175.0 / 128.0,
        ),
        (
            "bf16-conv2d-stride_dilation_padding-1",
            1,
            9.0 / 128.0,
            399.0 / 256.0,
            13.0 / 8.0,
            209.0 / 128.0,
        ),
    ] {
        let case = cases()
            .into_iter()
            .find(|case| case.case_id == identity)
            .unwrap();

        let targets = typed_oracle::targets(&case).unwrap();
        assert_eq!(targets.gradients[1].values[lane], first + second);

        let forms = typed_oracle::native_forms(&case, 1).unwrap();
        assert_eq!(forms[0][lane], expected, "{identity} beta-one publication");
        assert_eq!(forms[1][lane], expected);
        assert_ne!(
            forms[0][lane], extra_store,
            "{identity} must not store the batch dot separately"
        );
    }
}
