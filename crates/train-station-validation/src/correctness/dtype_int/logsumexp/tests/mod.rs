use crate::correctness::{CheckStatus, ObligationKind};
use crate::worker::EncodedTensor;

#[test]
fn every_promoted_logsumexp_dtype_has_native_or_gap_rows_and_rejects_faults() {
    let cases = crate::correctness::dtype_int::family_cases("logsumexp_int").unwrap();
    for dtype in super::HOST_DTYPES {
        let case = cases
            .iter()
            .find(|case| case.scenario == format!("{dtype}_expanded"))
            .unwrap();
        let scenario = crate::correctness::dtype_int::scenarios("logsumexp_int")
            .into_iter()
            .find(|scenario| scenario.name == case.scenario)
            .unwrap();
        let crate::correctness::dtype_int::Expect::Value { shape, bytes } = scenario.expect else {
            panic!("value case")
        };

        assert_eq!(
            scenario.kind == ObligationKind::ReferenceGap,
            matches!(dtype, "i128" | "u128")
        );
        assert_eq!(scenario.reference, !matches!(dtype, "i128" | "u128"));

        let output = EncodedTensor::new(
            shape.iter().map(|&extent| extent as u64).collect(),
            bytes.clone(),
        );

        assert_eq!(
            super::accuracy(case, &output).0,
            CheckStatus::Pass,
            "{dtype}"
        );

        let mut fault = bytes;
        fault[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        let output = EncodedTensor::new(shape.iter().map(|&extent| extent as u64).collect(), fault);

        assert_eq!(
            super::accuracy(case, &output).0,
            CheckStatus::Fail,
            "{dtype}"
        );
        assert!(!super::force_configs(case).is_empty(), "{dtype}");
    }
}

#[test]
fn promoted_logsumexp_zero_sign_is_exact_beside_the_unchanged_reduction_bound() {
    let cases = crate::correctness::dtype_int::family_cases("logsumexp_int").unwrap();
    for dtype in super::HOST_DTYPES {
        let case = cases
            .iter()
            .find(|case| case.scenario == format!("{dtype}_zero_scalar"))
            .unwrap();
        let positive = EncodedTensor::new(vec![], 0.0f32.to_le_bytes().to_vec());
        let negative = EncodedTensor::new(vec![], (-0.0f32).to_le_bytes().to_vec());

        assert_eq!(
            super::accuracy(case, &positive).0,
            CheckStatus::Pass,
            "{dtype}"
        );
        assert_eq!(
            super::accuracy(case, &negative).0,
            CheckStatus::Fail,
            "{dtype}"
        );
    }
}
