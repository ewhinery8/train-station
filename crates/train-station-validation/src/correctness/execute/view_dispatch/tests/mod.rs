use super::{aliases, row};
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::{CheckStatus, SeedCase, seed_cases_for};
use crate::worker::{CandidateCall, CandidateRegistry, PathId, WorkerOutcome};

fn receipt(case: &SeedCase) -> SplitOutcome {
    let inputs = case.fixture.import().unwrap();
    let outputs = CandidateRegistry::seed()
        .unwrap()
        .invoke(CandidateCall {
            name: case.contract.name(),
            version: case.contract.semantic_version(),
            attributes: &case.attributes,
            inputs: &inputs,
        })
        .unwrap();
    let WorkerOutcome::Outputs(outputs) = crate::worker::process::encode_outputs(&outputs).unwrap()
    else {
        unreachable!()
    };

    SplitOutcome {
        outputs,
        grads: Vec::new(),
        paths: Vec::new(),
    }
}

#[test]
fn semantic_alias_dispatch_rejects_force_trace_fixture_and_copy_faults() {
    let mut count = 0;
    for family in ["select", "index", "unfold"] {
        for case in seed_cases_for(family, true)
            .unwrap()
            .into_iter()
            .filter(|case| case.force_path.is_some() && !case.gap)
        {
            let mut actual = receipt(&case);
            assert_eq!(
                row(&case, &actual).status,
                CheckStatus::Pass,
                "{}",
                case.case_id
            );

            assert!(actual.paths.is_empty());
            for fault in 0..4 {
                let mut changed = case.clone();
                match fault {
                    0 => changed.force_path.as_mut().unwrap().0.push_str("_other"),
                    1 => changed.force_path.as_mut().unwrap().1 = "2.0.0".into(),
                    2 => changed.path.push_str("_other"),
                    _ => changed.attributes.clear(),
                }
                assert_eq!(
                    row(&changed, &actual).status,
                    CheckStatus::Fail,
                    "{} fault {fault}",
                    case.case_id
                );
            }

            actual.paths.push(PathId::new(&case.path, "1.0.0"));
            assert_eq!(row(&case, &actual).status, CheckStatus::Fail);
            actual.paths.clear();
            actual.outputs.clear();
            assert_eq!(row(&case, &actual).status, CheckStatus::Fail);
            count += 1;
        }
    }
    assert_eq!(count, 26);

    let _guard = train_station::no_grad();
    let input = train_station::Tensor::from_iter([1.0f32, 2.0], &[2]).unwrap();
    let mut independent = train_station::Tensor::from_iter([1.0f32], &[1]).unwrap();
    assert!(!aliases(&input, &mut independent).unwrap());
    let mut empty = train_station::Tensor::from_iter(std::iter::empty::<f32>(), &[0]).unwrap();
    assert!(!aliases(&input, &mut empty).unwrap());

    let mut alias = input
        .slice(0, train_station::SliceRange::new(0, 0))
        .unwrap();
    assert!(aliases(&input, &mut alias).unwrap());
}
