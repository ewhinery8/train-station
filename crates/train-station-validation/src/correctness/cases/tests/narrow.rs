//! Signed-start witnesses for the slice/view recipe, with an independent coordinate oracle.

use train_station::{BackwardOptions, ErrorKind, Tensor};

use crate::contract::{ViewProbeValidation, ViewWords};
use crate::correctness::cases::SeedCase;
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::worker::{EncodedTensor, GradSlot};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationOperation,
    ViewRecipe,
};

const CHECKS: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn cases() -> Vec<SeedCase> {
    [
        ("negative_start", -5i32, 3u32),
        ("negative_boundary", -19, 19),
        ("empty", -1, 0),
        ("tail", -17, 17),
    ]
    .into_iter()
    .map(|(scenario, start, length)| {
        let row = LedgerRow::new_typed(
            ("view_probe", 1, "narrow_view", scenario, "f32"),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, CHECKS),
        );
        let values: Vec<_> = (0..38).map(|index| index as f32 + 0.25).collect();
        let fixture = Fixture::new(
            vec![StorageBase::new("input", vec![2, 19], bytes(&values))],
            vec![FixtureTensor::new(
                "input",
                TensorLayout {
                    shape: vec![2, 19],
                    byte_strides: vec![76, 4],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "input".into(),
                    leaf_id: Some("leaf-input".into()),
                    view_recipe: ViewRecipe::Identity,
                },
            )],
        );

        SeedCase {
            case_id: format!("view-probe-narrow-{scenario}"),
            family: "view_probe".into(),
            path: "narrow_view".into(),
            contract: ViewProbeValidation::contract(),
            fixture,
            attributes: [4, (-1i32) as u32, start as u32, length]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            scenario: scenario.into(),
            obligation_ids: vec![row.id().into()],
            derivative_order: 1,
            expected_error: false,
            expected_error_kind: None,
            seed: Some(
                (0..2 * length)
                    .map(|index| (index % 7 + 1) as f32 * if index % 2 == 0 { 0.25 } else { -0.5 })
                    .collect(),
            ),
            seed_wide: None,
            force_path: None,
            checks: CHECKS.to_vec(),
            equivalence: "direct",
            gap: false,
        }
    })
    .collect()
}

fn window(case: &SeedCase) -> (i64, usize) {
    let start = i32::from_le_bytes(case.attributes[8..12].try_into().unwrap());
    let length = u32::from_le_bytes(case.attributes[12..16].try_into().unwrap());
    (i64::from(start), length as usize)
}

fn expected(case: &SeedCase) -> (EncodedTensor, Vec<GradSlot>) {
    let (start, length) = window(case);
    let origin = (19 + start) as usize;
    let seed = case.seed.as_ref().unwrap();
    let mut values = Vec::new();
    let mut gradient = vec![0.0; 38];

    for row in 0..2 {
        for column in 0..length {
            let parent = row * 19 + origin + column;
            values.push(parent as f32 + 0.25);
            gradient[parent] = seed[row * length + column];
        }
    }

    (
        EncodedTensor::new(vec![2, length as u64], bytes(&values)),
        vec![GradSlot::Defined(EncodedTensor::new(
            vec![2, 19],
            bytes(&gradient),
        ))],
    )
}

#[test]
fn narrow_negative_start_rows_check_values_seeded_vjps_and_injected_faults() {
    let cases = cases();
    assert_eq!(cases.len(), 4);
    for case in &cases {
        assert_eq!(case.obligation_ids.len(), 1);
        let inputs = case.fixture.import().unwrap();
        let input = &inputs[0];
        let (start, length) = window(case);
        let attributes = ViewWords::decode(&case.attributes).unwrap();
        let output = ViewProbeValidation::candidate(&attributes, &inputs)
            .unwrap()
            .remove(0);

        assert_eq!(output.shape(), [2, length]);
        assert_eq!(output.layout().byte_strides(), [76, 4]);

        if length != 0 {
            assert_eq!(output.layout().byte_offset(), (19 + start) as usize * 4);
        }

        let actual = EncodedTensor::new(
            vec![2, length as u64],
            bytes(&output.to_vec::<f32>().unwrap()),
        );

        let (truth, gradients) = expected(case);
        assert!(judge_outputs(&[actual], &truth), "{}", case.case_id);

        let seed = Tensor::from_slice(case.seed.as_ref().unwrap())
            .unwrap()
            .reshape(&[2, length])
            .unwrap();

        output
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .unwrap();

        let actual = GradSlot::Defined(EncodedTensor::new(
            vec![2, 19],
            bytes(&input.grad().unwrap().to_vec::<f32>().unwrap()),
        ));
        assert!(judge_grads(&[actual], &gradients), "{}", case.case_id);

        // A wrong scatter is visible even for the empty window: the planted contribution
        // must fail rather than disappear in a zero-test or empty-output shortcut.
        let GradSlot::Defined(gradient) = &gradients[0] else {
            unreachable!()
        };
        let mut fault = gradient.bytes().to_vec();
        fault[..4].copy_from_slice(&123.0f32.to_le_bytes());
        assert!(!judge_grads(
            &[GradSlot::Defined(EncodedTensor::new(vec![2, 19], fault))],
            &gradients
        ));
        assert!(!judge_grads(&[GradSlot::Unused], &gradients));
        let wrong_shape = EncodedTensor::new(vec![2 * length as u64], truth.bytes().to_vec());
        assert!(!judge_outputs(&[wrong_shape], &truth));
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn narrow_signed_view_recipe_matches_native_values_and_nonuniform_vjps() {
    use crate::worker::{CaseRequest, ProtocolLimits, RunKind, WorkerOutcome, probe_native_case};

    for case in cases() {
        let (_, length) = window(&case);

        let request = CaseRequest::new(
            &case.case_id,
            (case.contract.name(), case.contract.semantic_version()),
            (case.attributes.clone(), case.fixture.encode().unwrap()),
        )
        .with_run_kind(RunKind::Vjp)
        .with_seed(EncodedTensor::new(
            vec![2, length as u64],
            bytes(case.seed.as_ref().unwrap()),
        ));

        let WorkerOutcome::Checked { outputs, grads, .. } =
            probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap()
        else {
            panic!("native narrow must return forward values and gradients")
        };

        let (truth, gradients) = expected(&case);
        assert!(judge_outputs(&outputs, &truth), "{}", case.case_id);
        assert!(judge_grads(&grads, &gradients), "{}", case.case_id);
    }
}

#[test]
fn narrow_signed_view_rejects_out_of_range_starts_and_windows() {
    let case = cases().remove(0);
    let inputs = case.fixture.import().unwrap();

    for (start, length) in [(-20, 1), (-1, 2), (20, 0), (0, usize::MAX)] {
        let error = inputs[0]
            .narrow(-1, start, length)
            .expect_err("invalid narrow");
        assert_eq!(error.kind(), ErrorKind::Index);
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn narrow_native_recipe_rejects_invalid_windows_and_truncated_words() {
    use crate::worker::{CaseRequest, ProtocolLimits, probe_native_case};

    let case = cases().remove(0);
    for words in [
        vec![4u32, (-1i32) as u32, (-20i32) as u32, 1],
        vec![4, (-1i32) as u32, (-1i32) as u32, 2],
        vec![4, 2, 0, 0],
    ] {
        let request = CaseRequest::new(
            "narrow-invalid-window",
            ("view_probe", "1.0.0"),
            (
                words.into_iter().flat_map(u32::to_le_bytes).collect(),
                case.fixture.encode().unwrap(),
            ),
        );
        let error = probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap_err();
        assert_eq!(error.operation_kind(), Some(ErrorKind::Index));
    }

    let request = CaseRequest::new(
        "narrow-truncated-attributes",
        ("view_probe", "1.0.0"),
        (
            case.attributes[..12].to_vec(),
            case.fixture.encode().unwrap(),
        ),
    );

    assert!(probe_native_case(&request, ProtocolLimits::DEFAULT).is_err());
}
