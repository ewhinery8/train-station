//! Reproducible word-level numerical provenance across a retained candidate and its replacement.
#![allow(clippy::print_stderr)]

use std::path::PathBuf;

use super::super::{CheckStatus, EncodedTensor, GradSlot, dtype_complex, judge, split_outcome};
use crate::worker::{
    BackendKind, CaseRequest, IsolatedWorker, RunKind, WorkerConfiguration, WorkerRole,
    WorkerSettings, file_sha256,
};

fn worker(variable: &str) -> IsolatedWorker {
    let path = PathBuf::from(std::env::var_os(variable).expect("assigned candidate binary"));
    eprintln!(
        "L2 artifact variable={variable} path={} sha256={}",
        path.display(),
        file_sha256(&path).unwrap()
    );

    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT,
    )
    .unwrap();
    let mut worker = IsolatedWorker::spawn(&path, configuration).unwrap();
    worker.handshake(WorkerRole::Candidate).unwrap();

    worker
}

fn record_changes(
    (family, scenario, order, slot): (&str, &dtype_complex::Scenario, u32, usize),
    (old, current, expected): (&EncodedTensor, &EncodedTensor, &EncodedTensor),
) -> (usize, usize) {
    for (label, comparison) in [("prechange", old), ("independent", expected)] {
        let result = if dtype_complex::is_math(family) {
            dtype_complex::judge_math(
                dtype_complex::math_rule(family, order, scenario, false),
                current,
                comparison,
                scenario.narrow,
            )
        } else {
            judge(
                std::slice::from_ref(current),
                std::slice::from_ref(comparison),
                scenario.narrow,
            )
        };

        assert_eq!(
            result.0,
            CheckStatus::Pass,
            "{family}/{} order={order} slot={slot} {label}: {:?}",
            scenario.name,
            result.1
        );
    }

    assert_eq!(old.shape(), current.shape());
    assert_eq!(old.bytes().len(), current.bytes().len());

    let width = if scenario.narrow { 4 } else { 8 };
    let mut changed = 0;
    for (component, ((old, current), expected)) in old
        .bytes()
        .chunks_exact(width)
        .zip(current.bytes().chunks_exact(width))
        .zip(expected.bytes().chunks_exact(width))
        .enumerate()
    {
        if old == current {
            continue;
        }

        let word = |bytes: &[u8]| {
            let mut word = [0; 8];
            word[..width].copy_from_slice(bytes);
            u64::from_le_bytes(word)
        };

        eprintln!(
            "L2 changed family={family} case={} order={order} slot={slot} width={} component={component} old={:#018x} current={:#018x} independent={:#018x} accuracy=pass",
            scenario.name,
            width * 8,
            word(old),
            word(current),
            word(expected)
        );
        changed += 1;
    }

    (current.bytes().len() / width, changed)
}

fn real_asin_changes(old: &mut IsolatedWorker, current: &mut IsolatedWorker) -> (usize, usize) {
    let inputs = [
        -1.0f32,
        -f32::from_bits(1.0f32.to_bits() - 1),
        -0.75,
        -0.5,
        -0.0001,
        -f32::from_bits(1),
        -0.0,
        0.0,
        f32::from_bits(1),
        0.0001,
        0.5,
        0.75,
        f32::from_bits(1.0f32.to_bits() - 1),
        1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];

    let shape = vec![inputs.len()];
    let fixture = crate::Fixture::new(
        vec![crate::StorageBase::new(
            "input",
            shape.clone(),
            inputs.into_iter().flat_map(f32::to_le_bytes).collect(),
        )],
        vec![crate::FixtureTensor::new(
            "input",
            crate::TensorLayout {
                shape,
                byte_strides: vec![4],
                byte_offset: 0,
            },
            crate::TensorIdentity {
                base_id: "input".into(),
                leaf_id: None,
                view_recipe: crate::ViewRecipe::Identity,
            },
        )],
    );

    let request = CaseRequest::new(
        "permissive_real_asin",
        ("asin", "1.0.0"),
        (Vec::new(), fixture.encode().unwrap()),
    );

    let old = split_outcome(old.execute(&request).unwrap()).unwrap();
    let current = split_outcome(current.execute(&request).unwrap()).unwrap();

    assert_eq!(old.outputs.len(), 1);
    assert_eq!(current.outputs.len(), 1);
    assert_eq!(old.outputs[0].bytes().len(), inputs.len() * 4);
    assert_eq!(current.outputs[0].bytes().len(), inputs.len() * 4);

    let mut changed = 0;
    for (component, ((old, current), input)) in old.outputs[0]
        .bytes()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(current.outputs[0].bytes().as_chunks::<4>().0)
        .zip(inputs)
        .enumerate()
    {
        let old = f32::from_le_bytes(*old);
        let current = f32::from_le_bytes(*current);
        let expected = f64::from(input).asin() as f32;

        if expected.is_nan() {
            assert!(old.is_nan() && current.is_nan());
        } else if expected == 0.0 {
            assert_eq!(old.to_bits(), expected.to_bits());
            assert_eq!(current.to_bits(), expected.to_bits());
        } else {
            assert!(current.to_bits().abs_diff(expected.to_bits()) <= 1);
            assert!(current.to_bits().abs_diff(old.to_bits()) <= 2);
        }

        if old.to_bits() != current.to_bits() {
            eprintln!(
                "L2 changed family=asin_real case=permissive_real_asin order=0 slot=0 width=32 component={component} old={:#018x} current={:#018x} independent={:#018x} accuracy=pass",
                old.to_bits(),
                current.to_bits(),
                expected.to_bits()
            );
            changed += 1;
        }
    }

    (inputs.len(), changed)
}

#[test]
#[ignore = "requires source-matched TRAIN_STATION_PRECHANGE_CANDIDATE and TRAIN_STATION_CURRENT_CANDIDATE"]
fn permissive_complex_replacements_report_changed_words_with_independent_accuracy() {
    let mut old = worker("TRAIN_STATION_PRECHANGE_CANDIDATE");
    let mut current = worker("TRAIN_STATION_CURRENT_CANDIDATE");

    let (mut cases, mut components, mut changed) = (0, 0, 0);
    let families = dtype_complex::MATH_FAMILIES
        .iter()
        .copied()
        .filter(|family| !matches!(*family, "abs" | "neg"))
        .chain(["pow", "pow_scalar"]);
    for family in families {
        for scenario in dtype_complex::scenarios(family) {
            let mut request = CaseRequest::new(
                &scenario.name,
                (family, "1.0.0"),
                (
                    scenario.attributes.clone(),
                    scenario.fixture.encode().unwrap(),
                ),
            );

            if dtype_complex::has_gradient(family) {
                request = request
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(scenario.seed.clone());
            }

            let old = split_outcome(old.execute(&request).unwrap()).unwrap();
            let current = split_outcome(current.execute(&request).unwrap()).unwrap();
            assert_eq!(old.outputs.len(), 1);
            assert_eq!(current.outputs.len(), 1);

            let (tested, differences) = record_changes(
                (family, &scenario, 0, 0),
                (&old.outputs[0], &current.outputs[0], &scenario.output),
            );
            components += tested;
            changed += differences;

            assert_eq!(old.grads.len(), scenario.gradients.len());
            assert_eq!(current.grads.len(), scenario.gradients.len());

            for (slot, ((old, current), expected)) in old
                .grads
                .iter()
                .zip(&current.grads)
                .zip(&scenario.gradients)
                .enumerate()
            {
                let (GradSlot::Defined(old), GradSlot::Defined(current)) = (old, current) else {
                    panic!(
                        "{family}/{} gradient slot={slot} is undefined",
                        scenario.name
                    );
                };

                let (tested, differences) =
                    record_changes((family, &scenario, 1, slot), (old, current, expected));
                components += tested;
                changed += differences;
            }

            cases += 1;
        }
    }

    let (tested, differences) = real_asin_changes(&mut old, &mut current);
    cases += 1;
    components += tested;
    changed += differences;

    assert!(cases > 0 && components > 0);
    eprintln!("L2 changed-word audit cases={cases} components={components} changed={changed}");
}
