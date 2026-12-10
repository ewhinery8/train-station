use train_station::ErrorKind;

use crate::ValidationErrorKind;
use crate::correctness::CheckStatus;
use crate::correctness::SeedCase;
use crate::correctness::dtype_half::arithmetic::Incumbent;
use crate::correctness::dtype_half::{
    arithmetic_accepted, arithmetic_fixture, cases, is_arithmetic_case,
};
use crate::correctness::execute::half_quotient::exact;
use crate::correctness::execute::helpers::expected_error_row;
use crate::worker::{EncodedTensor, WorkerOutcome};

fn fixture_cases(family: &str) -> Vec<SeedCase> {
    cases(family)
        .unwrap()
        .into_iter()
        .filter(|case| is_arithmetic_case(case) && case.derivative_order == 0)
        .collect()
}

fn failure(operation_kind: ErrorKind) -> WorkerOutcome {
    WorkerOutcome::Failure {
        kind: ValidationErrorKind::Operation,
        message: String::new(),
        operation_kind: Some(operation_kind),
        mutation_atomic: true,
    }
}

#[test]
fn half_arithmetic_forward_gate_rejects_an_f32_result_a_wrong_rounding_and_a_wrong_shape() {
    let (mut promoted_faults, mut rounding_faults, mut shape_faults) = (0, 0, 0);
    let mut converted_faults = 0;

    for case in ["add", "sub", "mul", "div"]
        .into_iter()
        .flat_map(fixture_cases)
    {
        if case.expected_error {
            continue;
        }
        let (fixture, _) = arithmetic_fixture(&case.scenario).unwrap();
        let accepted = arithmetic_accepted(fixture);
        assert_eq!(
            exact(accepted, fixture.half, std::slice::from_ref(accepted)).0,
            CheckStatus::Pass
        );

        // The pre-switch result of a promoted pair: the same operation computed as F32.
        if let Incumbent::Float32(promoted) = &fixture.incumbent {
            let outputs = [promoted.clone()];
            assert_eq!(exact(accepted, fixture.half, &outputs).0, CheckStatus::Fail);
            promoted_faults += 1;
        }

        // The half-converted single-element second operand of `mul`/`div`, where ATen reads
        // the original value.
        if let Incumbent::ConvertedScalar(converted) = &fixture.incumbent {
            let outputs = [converted.clone()];
            assert_eq!(exact(accepted, fixture.half, &outputs).0, CheckStatus::Fail);
            converted_faults += 1;
        }

        // One half ulp away in the last element.
        if let Some((last, _)) = accepted.bytes().as_chunks::<2>().0.split_last() {
            let mut bytes = accepted.bytes().to_vec();
            let end = bytes.len();
            bytes[end - 2] = last[0] ^ 1;
            let outputs = [EncodedTensor::new(accepted.shape().to_vec(), bytes)];
            if exact(accepted, fixture.half, &outputs).0 == CheckStatus::Fail {
                rounding_faults += 1;
            }
        }

        let mut reshaped = accepted.shape().to_vec();
        reshaped.push(1);
        let outputs = [EncodedTensor::new(reshaped, accepted.bytes().to_vec())];
        assert_eq!(exact(accepted, fixture.half, &outputs).0, CheckStatus::Fail);
        shape_faults += 1;
    }

    // N10 added an empty `[2^30, 2^30, 0]` result for each operation and half dtype:
    // eight shape-only faults, with no elements to perturb or promoted result to reject.
    assert_eq!(
        (promoted_faults, converted_faults, shape_faults),
        (602, 52, 1348)
    );
    assert!(rounding_faults > 500, "{rounding_faults}");
}

#[test]
fn half_arithmetic_refusal_gate_rejects_an_accepted_subtraction_and_a_wrong_error_kind() {
    let case = fixture_cases("sub")
        .into_iter()
        .find(|case| case.expected_error)
        .expect("a Bool subtraction case");
    let reference = failure(ErrorKind::Dtype);

    let honest = expected_error_row(&case, &failure(ErrorKind::Dtype), &reference);
    assert_eq!(honest.status, CheckStatus::Pass);

    // The core accepts the Bool subtraction and returns a tensor.
    let row = expected_error_row(&case, &WorkerOutcome::Outputs(Vec::new()), &reference);
    assert_eq!(row.status, CheckStatus::Fail);

    // The core refuses it with another error kind.
    let row = expected_error_row(&case, &failure(ErrorKind::Shape), &reference);
    assert_eq!(row.status, CheckStatus::Fail);
}
