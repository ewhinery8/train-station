//! Public-operation recipes; no experiment variant is selected here.

use train_station::CpuThreading;

use super::census::Census;
use super::frozen::{BUDGETS, staged_lazy, values_fixture, words};
use crate::ValidationError;
use crate::worker::stages::Stage;
use crate::worker::{TimingScope, TimingTicket};

const SCOPES: [TimingScope; 2] = [TimingScope::ForwardCold, TimingScope::ForwardWarm];

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    let origin = "trial-epilogue";
    for rows in [1, 256] {
        for scope in SCOPES {
            for budget in BUDGETS {
                insert(
                    (census, origin, format!("rows{rows}")),
                    (&[31, 1], &[vec![rows, 64], vec![64, 64], vec![64]]),
                    (scope, budget),
                )?;
            }
        }
    }

    let origin = "trial-stream-store";
    for count in [8192, 16_777_216] {
        for operation in 0..2 {
            for consumer in 0..2 {
                for scope in SCOPES {
                    for budget in BUDGETS {
                        insert(
                            (
                                census,
                                origin,
                                format!("op{operation}-consumer{consumer}-n{count}-ordinary"),
                            ),
                            (
                                &[32, 1, operation, consumer, count, 6, 1 << 30],
                                &std::array::from_fn::<_, 6, _>(|_| vec![count as usize]),
                            ),
                            (scope, budget),
                        )?;
                    }
                }
            }
        }
    }

    let origin = "trial-destination";
    for count in [16, 8192, 65_536, 1_048_576] {
        for mode in 0..4 {
            for scope in SCOPES {
                for budget in BUDGETS {
                    insert(
                        (census, origin, format!("mode{mode}-n{count}-snapshot")),
                        (
                            &[33, 1, mode, count],
                            &[vec![count as usize], vec![count as usize]],
                        ),
                        (scope, budget),
                    )?;
                }
            }
        }
    }

    let origin = "workload-inline-layer";
    for mode in 0..5 {
        for large in [false, true] {
            for scope in SCOPES {
                for budget in BUDGETS {
                    insert(
                        (census, origin, format!("mode{mode}-large{large}")),
                        (&[34, 1, mode], &attribute_shapes(mode, large)),
                        (scope, budget),
                    )?;
                }
            }
        }
    }

    for (definition, disposition) in [
        (
            "trial-epilogue",
            "current explicit one-layer biased Linear then ReLU; no epilogue optimization selected; promotion requires the owner's matched timing evidence",
        ),
        (
            "trial-destination",
            "current public add_ snapshot/rebind baseline with reset outside warm compute; no destination-reuse optimization selected",
        ),
        (
            "trial-stream-store",
            "ordinary-store Add/Copy baseline with three rotating slots and Sum/drop consumers; streaming-store variant remains unselected",
        ),
        (
            "workload-inline-layer",
            "real public attribute capture and two-input Add control resolved; dependencies retained; allocation counters and timing remain separate owner evidence",
        ),
    ] {
        census
            .dispositions
            .insert(definition.into(), disposition.into());
    }

    Ok(())
}

fn attribute_shapes(mode: u32, large: bool) -> Vec<Vec<usize>> {
    let shape = if large {
        vec![256, 1024]
    } else if mode <= 1 {
        vec![4, 7]
    } else {
        vec![16]
    };
    match mode {
        1 => vec![shape.clone(), vec![shape[1]], vec![shape[1]]],
        3 | 4 => vec![shape.clone(), shape],
        _ => vec![shape],
    }
}

fn insert(
    (census, origin, label): (&mut Census, &str, String),
    (attributes, shapes): (&[u32], &[Vec<usize>]),
    (scope, (permission, workers)): (TimingScope, (CpuThreading, u32)),
) -> Result<(), ValidationError> {
    let ticket = TimingTicket::new(scope, 1, workers).with_tracking(0);
    staged_lazy(
        census,
        (
            origin,
            case_id(origin, &label, (scope, permission, workers)),
            "graph_probe",
        ),
        (permission, ticket, words(attributes), |attributes| {
            Stage::new(attributes, values_fixture(shapes, ("f32", 0), false), None)
        }),
    )
}

fn case_id(
    origin: &str,
    label: &str,
    (scope, permission, workers): (TimingScope, CpuThreading, u32),
) -> String {
    format!(
        "{origin}-{label}-{}-{}-w{workers}",
        scope.as_str(),
        super::frozen::permission_name(permission)
    )
}

#[cfg(test)]
fn request(
    (origin, label): (&str, String),
    (attributes, shapes): (&[u32], &[Vec<usize>]),
    (scope, (permission, workers)): (TimingScope, (CpuThreading, u32)),
) -> Result<crate::worker::CaseRequest, ValidationError> {
    super::frozen::staged(
        (
            case_id(origin, &label, (scope, permission, workers)),
            "graph_probe",
        ),
        Stage::new(
            words(attributes),
            values_fixture(shapes, ("f32", 0), false),
            None,
        ),
        (
            permission,
            TimingTicket::new(scope, 1, workers).with_tracking(0),
        ),
    )
}

#[cfg(test)]
pub(super) fn smoke_requests() -> Result<Vec<crate::worker::CaseRequest>, ValidationError> {
    let mut requests = Vec::new();
    for scope in SCOPES {
        let policy = (scope, (CpuThreading::CallerOnly, 1));

        requests.push(request(
            ("practical-epilogue", "one-layer".into()),
            (&[31, 1], &[vec![1, 64], vec![64, 64], vec![64]]),
            policy,
        )?);

        for operation in 0..2 {
            for consumer in 0..2 {
                requests.push(request(
                    (
                        "practical-rotating",
                        format!("op{operation}-consumer{consumer}"),
                    ),
                    (
                        &[32, 1, operation, consumer, 16, 6, 1 << 30],
                        &std::array::from_fn::<_, 6, _>(|_| vec![16]),
                    ),
                    policy,
                )?);
            }
        }

        for mode in 0..4 {
            requests.push(request(
                ("practical-destination", format!("mode{mode}")),
                (&[33, 1, mode, 16], &[vec![16], vec![16]]),
                policy,
            )?);
        }

        for mode in 0..5 {
            requests.push(request(
                ("practical-attributes", format!("mode{mode}")),
                (&[34, 1, mode], &attribute_shapes(mode, false)),
                policy,
            )?);
        }
    }
    Ok(requests)
}
