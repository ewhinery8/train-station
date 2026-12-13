//! Concrete operation recipes; experimental variants keep their own prerequisite records.

use train_station::runtime::CpuThreading;

use super::census::Census;
use crate::worker::stages::{Stage, StageSet};
use crate::worker::{CaseRequest, ProtocolLimits, RunKind, TimingScope, TimingTicket};
use crate::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ValidationError, ViewRecipe,
};

pub(super) const LIMITS: ProtocolLimits = ProtocolLimits::scaled(512 * 1024 * 1024);
pub(super) const BUDGETS: [(CpuThreading, u32); 3] = [
    (CpuThreading::CallerOnly, 1),
    (CpuThreading::HelpersAllowed, 1),
    (CpuThreading::HelpersAllowed, 4),
];

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    linear(census)?;
    chain(census)?;
    add_gate(census)?;
    matmul(census)?;
    construction(census)?;
    super::practical::resolve(census)?;
    super::iteration::resolve(census)
}

fn linear(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "workload-linear-bias";
    for (rows, columns) in [(1, 8), (1, 1), (64, 64)] {
        for scope in [
            TimingScope::ForwardCold,
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
        ] {
            for (permission, workers) in BUDGETS {
                let tracking = if backward(scope) { 7 } else { 0 };
                let ticket = TimingTicket::new(scope, 1, workers).with_tracking(tracking);
                staged_lazy(
                    census,
                    (
                        origin,
                        format!(
                            "{origin}-{rows}x{columns}-{}-{}-w{workers}",
                            scope.as_str(),
                            permission_name(permission)
                        ),
                        "linear",
                    ),
                    (permission, ticket, vec![], |attributes| {
                        let fixture = values_fixture(
                            &[vec![rows, columns], vec![columns, columns], vec![columns]],
                            ("f32", tracking),
                            false,
                        );
                        let seed = backward(scope).then(|| seed_fixture(&[rows, columns], "f32"));
                        Stage::new(attributes, fixture, seed)
                    }),
                )?;
            }
        }
    }
    Ok(())
}

fn chain(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "workload-deferred-chain";
    for count in [16, 65_536] {
        for length in [1, 16, 64] {
            for scope in [
                TimingScope::ForwardCold,
                TimingScope::ForwardWarm,
                TimingScope::ForwardBackward,
            ] {
                for (permission, workers) in BUDGETS {
                    for fusion in [false, true] {
                        let tracking = u8::from(backward(scope));
                        let attributes = words(&[24, 1, length, u32::from(fusion)]);
                        let ticket = TimingTicket::new(scope, 1, workers).with_tracking(tracking);
                        staged_lazy(
                            census,
                            (
                                origin,
                                format!(
                                    "{origin}-n{count}-length{length}-fusion{fusion}-{}-{}-w{workers}",
                                    scope.as_str(),
                                    permission_name(permission)
                                ),
                                "graph_probe",
                            ),
                            (permission, ticket, attributes, |attributes| {
                                let fixture =
                                    values_fixture(&[vec![count]], ("f32", tracking), false);
                                let seed = backward(scope).then(|| seed_fixture(&[count], "f32"));
                                Stage::new(attributes, fixture, seed)
                            }),
                        )?;
                    }
                }
            }
        }
    }

    Ok(())
}

fn add_gate(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "workload-add-gate";
    for count in [8192, 8193, 16_383, 16_384, 16_385, 32_768, 65_535, 65_536] {
        for scope in [
            TimingScope::ForwardCold,
            TimingScope::ForwardWarm,
            TimingScope::ForwardBackward,
        ] {
            for (permission, workers) in [
                (CpuThreading::CallerOnly, 1),
                (CpuThreading::HelpersAllowed, 1),
                (CpuThreading::HelpersAllowed, 2),
                (CpuThreading::HelpersAllowed, 4),
                (CpuThreading::HelpersAllowed, 0),
            ] {
                let tracking = if backward(scope) { 3 } else { 0 };
                let ticket = TimingTicket::new(scope, 1, workers).with_tracking(tracking);
                staged_lazy(
                    census,
                    (
                        origin,
                        format!(
                            "{origin}-n{count}-{}-{}-w{workers}",
                            scope.as_str(),
                            permission_name(permission)
                        ),
                        "add",
                    ),
                    (permission, ticket, vec![], |attributes| {
                        let fixture =
                            values_fixture(&[vec![count], vec![count]], ("f32", tracking), false);
                        let seed = backward(scope).then(|| seed_fixture(&[count], "f32"));
                        Stage::new(attributes, fixture, seed)
                    }),
                )?;
            }
        }
    }
    Ok(())
}

fn construction(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "trial-ingest-fill";
    for count in [0, 1, 16, 8192, 9_625_000, 38_500_000] {
        for mode in 0..5 {
            for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
                for (permission, workers) in BUDGETS {
                    staged_lazy(
                        census,
                        (
                            origin,
                            format!(
                                "{origin}-mode{mode}-n{count}-{}-{}-w{workers}",
                                scope.as_str(),
                                permission_name(permission)
                            ),
                            "graph_probe",
                        ),
                        (
                            permission,
                            TimingTicket::new(scope, 1, workers).with_tracking(0),
                            words(&[27, 1, mode, count as u32]),
                            |attributes| {
                                let fixture = if matches!(mode, 0 | 4) {
                                    values_fixture(&[vec![count]], ("f32", 0), false)
                                } else {
                                    Fixture::new(vec![], vec![])
                                };
                                Stage::new(attributes, fixture, None)
                            },
                        ),
                    )?;
                }
            }
        }
    }

    Ok(())
}

fn matmul(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "workload-matmul16plus";
    let available = crate::worker::granted_workers(0);
    let mut fixture = None;
    for workers in [1, 4, 8, 16, 32, 0] {
        for scope in [TimingScope::ForwardCold, TimingScope::ForwardWarm] {
            let case_id = format!("{origin}-2048x2048-{}-w{workers}", scope.as_str());
            if workers > available {
                census.dispositions.insert(case_id.clone(), format!("hardware-deferred: configured ceiling {workers} exceeds the admitted host allocation {available}; selector retained, no large-team utilization claim"));
            }
            staged_lazy(
                census,
                (origin, case_id, "matmul"),
                (
                    CpuThreading::HelpersAllowed,
                    TimingTicket::new(scope, 1, workers).with_tracking(0),
                    vec![],
                    |attributes| {
                        let fixture = fixture.get_or_insert_with(|| {
                            values_fixture(&[vec![2048, 2048], vec![2048, 2048]], ("f32", 0), false)
                        });
                        Stage::new(attributes, fixture.clone(), None)
                    },
                ),
            )?;
        }
    }
    Ok(())
}

pub(super) fn staged_lazy(
    census: &mut Census,
    (origin, case_id, operation): (&str, String, &str),
    (permission, ticket, attributes, stage): (
        CpuThreading,
        TimingTicket,
        Vec<u8>,
        impl FnOnce(Vec<u8>) -> Stage,
    ),
) -> Result<(), ValidationError> {
    // The marker is used only by experiment expansion in the metadata census.
    let metadata = CaseRequest::new(
        &case_id,
        (operation, "1.0.0"),
        (attributes.clone(), b"TSPF".to_vec()),
    )
    .with_run_kind(RunKind::DispatchProof)
    .with_timing(ticket);
    census.insert_lazy((metadata, origin), |_| {
        staged(
            (case_id, operation),
            stage(attributes),
            (permission, ticket),
        )
    })
}

pub(super) fn staged(
    (case_id, operation): (String, &str),
    stage: Stage,
    (permission, ticket): (CpuThreading, TimingTicket),
) -> Result<CaseRequest, ValidationError> {
    let attributes = stage.attributes().to_vec();
    let stages = StageSet::new(permission, vec![stage]);
    let payload = stages.encode(ticket, LIMITS).map_err(|error| {
        ValidationError::new(
            error.kind(),
            format!("{case_id}: immutable stage encoding failed: {error}"),
        )
    })?;
    let request = CaseRequest::new(case_id, (operation, "1.0.0"), (attributes, payload))
        .with_run_kind(RunKind::DispatchProof)
        .with_timing(ticket);
    stages.validate_request(&request)?;
    Ok(request)
}

pub(super) fn values_fixture(
    shapes: &[Vec<usize>],
    (dtype, tracking): (&str, u8),
    iteration: bool,
) -> Fixture {
    literal_fixture(shapes, (dtype, tracking), |index, ordinal| {
        if iteration {
            (index % 17) as f64 / 8.0 - 1.0
        } else {
            (((17 * index + 13 * ordinal + 101) % 251) as f64 - 125.0) / 1024.0
        }
    })
}

pub(super) fn literal_fixture(
    shapes: &[Vec<usize>],
    (dtype, tracking): (&str, u8),
    value: impl Fn(usize, usize) -> f64,
) -> Fixture {
    let width = if dtype == "f64" { 8 } else { 4 };
    let mut bases = Vec::with_capacity(shapes.len());
    let mut tensors = Vec::with_capacity(shapes.len());
    for (ordinal, shape) in shapes.iter().enumerate() {
        let name = format!("input{ordinal}");
        let mut values = Vec::with_capacity(shape.iter().product::<usize>() * width as usize);
        for index in 0..shape.iter().product() {
            let value = value(index, ordinal);
            if width == 8 {
                values.extend(value.to_le_bytes());
            } else {
                values.extend((value as f32).to_le_bytes());
            }
        }
        bases.push(StorageBase::typed(&name, dtype, (shape.clone(), values)));
        let mut strides = vec![width; shape.len()];
        for axis in (1..shape.len()).rev() {
            strides[axis - 1] = strides[axis] * shape[axis] as isize;
        }
        tensors.push(FixtureTensor::new(
            &name,
            TensorLayout {
                shape: shape.clone(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: name.clone(),
                leaf_id: (tracking & 1u8.checked_shl(ordinal as u32).unwrap_or(0) != 0)
                    .then(|| name.clone()),
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }
    Fixture::new(bases, tensors)
}

pub(super) fn seed_fixture(shape: &[usize], dtype: &str) -> Fixture {
    let mut bytes =
        Vec::with_capacity(shape.iter().product::<usize>() * if dtype == "f64" { 8 } else { 4 });
    for index in 0..shape.iter().product() {
        let value = ((index % 7) as f64 - 3.0) / 8.0;
        if dtype == "f64" {
            bytes.extend(value.to_le_bytes());
        } else {
            bytes.extend((value as f32).to_le_bytes());
        }
    }
    let mut strides = vec![if dtype == "f64" { 8 } else { 4 }; shape.len()];
    for axis in (1..shape.len()).rev() {
        strides[axis - 1] = strides[axis] * shape[axis] as isize;
    }
    Fixture::new(
        vec![StorageBase::typed("seed", dtype, (shape.to_vec(), bytes))],
        vec![FixtureTensor::new(
            "seed",
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "seed".into(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    )
}

pub(super) fn words(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

pub(super) const fn permission_name(permission: CpuThreading) -> &'static str {
    match permission {
        CpuThreading::CallerOnly => "caller-only",
        CpuThreading::HelpersAllowed => "helpers-allowed",
    }
}

pub(super) const fn backward(scope: TimingScope) -> bool {
    matches!(
        scope,
        TimingScope::ForwardBackward | TimingScope::BackwardOnly | TimingScope::RetainedBackward
    )
}
