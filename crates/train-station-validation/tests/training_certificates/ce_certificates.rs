//! Exact twenty-case finite-seed CE corpus; independent proof lives in certify_ce.py.
use std::path::PathBuf;

use train_station_validation::contract::CrossEntropyWords;
use train_station_validation::worker::{EncodedTensor, RunKind, WorkerRole, WorkerSettings};
use train_station_validation::{
    CaseRequest, Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

use crate::common::{require_release, worker};

use super::{capture, execute};

#[test]
#[ignore = "frozen release roles; exact finite-saturation CE proof capture"]
fn capture_cross_entropy_finite_seed_native_errors() {
    require_release("certificate authority requires release");

    let destination = std::env::var_os("TS90_CE_CERTIFICATE_CAPTURE").expect("CE capture path");
    let candidate_path =
        PathBuf::from(std::env::var_os("TS90_CANDIDATE_WORKER").expect("independent candidate"));
    let reference_path =
        PathBuf::from(std::env::var_os("TS90_REFERENCE_WORKER").expect("native reference"));

    let mut candidate = worker(
        &candidate_path,
        WorkerRole::Candidate,
        WorkerSettings::DEFAULT,
    );
    let mut reference = worker(
        &reference_path,
        WorkerRole::Reference,
        WorkerSettings::DEFAULT,
    );

    let mut captured = Vec::new();
    let smoothing = 0.2f64.to_bits();

    for rows in [1usize, 3] {
        for target in [0i64, 1] {
            for reduction in [0u64, 1, 2] {
                if rows == 3 && reduction == 1 {
                    continue;
                }

                for seed in [0x7f7f_ffffu32, 0xff7f_ffff] {
                    let id = format!(
                        "ce-saturated-r{rows}-t{target}-reduction{reduction}-seed{seed:08x}"
                    );

                    let inputs: Vec<_> = (0..rows).flat_map(|_| [0xc61c_4000u32, 0]).collect();
                    let seeds = vec![seed; if reduction == 0 { rows } else { 1 }];
                    let attributes = [reduction, (-100i64) as u64, smoothing];
                    let request = request(&id, (rows, target), (&inputs, &seeds, attributes));

                    let (candidate_forward, candidate_gradient) =
                        execute(&mut candidate, &request, 2);
                    let (native_forward, native_gradient) = execute(&mut reference, &request, 2);

                    captured.push(format!("{{\"id\":{id:?},\"family\":\"cross_entropy\",\"rows\":{rows},\"target\":{target},\"reduction\":{reduction},\"smoothing_bits\":{smoothing},\"attribute_words\":{attributes:?},\"input_bits\":{inputs:?},\"target_values\":{:?},\"seed_bits\":{seeds:?},\"candidate_forward_bits\":{candidate_forward:?},\"candidate_gradient_bits\":{candidate_gradient:?},\"native_forward_bits\":{native_forward:?},\"native_gradient_bits\":{native_gradient:?}}}", vec![target; rows]));
                }
            }
        }
    }

    assert_eq!(captured.len(), 20);
    std::fs::write(
        destination,
        capture(
            captured,
            (&candidate_path, &reference_path),
            (&mut candidate, &mut reference),
        ),
    )
    .unwrap();
}

fn request(
    id: &str,
    (rows, target): (usize, i64),
    (inputs, seeds, attributes): (&[u32], &[u32], [u64; 3]),
) -> CaseRequest {
    let tensor = |name: &str, shape: Vec<usize>, strides: Vec<isize>| {
        FixtureTensor::new(
            name,
            TensorLayout {
                shape,
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: (name == "logits").then(|| name.into()),
                view_recipe: ViewRecipe::Identity,
            },
        )
    };

    let fixture = Fixture::new(
        vec![
            StorageBase::new(
                "logits",
                vec![rows, 2],
                inputs.iter().flat_map(|word| word.to_le_bytes()).collect(),
            ),
            StorageBase::typed(
                "target",
                "i64",
                (
                    vec![rows],
                    (0..rows).flat_map(|_| target.to_le_bytes()).collect(),
                ),
            ),
        ],
        vec![
            tensor("logits", vec![rows, 2], vec![8, 4]),
            tensor("target", vec![rows], vec![8]),
        ],
    );

    CaseRequest::new(
        id,
        ("cross_entropy", "1.0.0"),
        (
            CrossEntropyWords(attributes).encode(),
            fixture.encode().unwrap(),
        ),
    )
    .with_run_kind(RunKind::Vjp)
    .with_seed(EncodedTensor::new(
        if attributes[0] == 0 {
            vec![rows as u64]
        } else {
            vec![]
        },
        seeds.iter().flat_map(|word| word.to_le_bytes()).collect(),
    ))
}
