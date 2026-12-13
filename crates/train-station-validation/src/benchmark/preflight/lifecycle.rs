//! Frozen memory, phase-change, queue and independent-process controller definitions.

use train_station::runtime::CpuThreading;

use super::census::Census;
use super::frozen::{staged, staged_lazy, values_fixture, words};
use crate::worker::stages::Stage;
use crate::worker::{CaseRequest, TimingScope, TimingTicket};
use crate::{Fixture, ValidationError};

const MEMORY_CASES: [&str; 16] = [
    "tiny",
    "variable",
    "chain",
    "fanout",
    "saved",
    "packed",
    "batched",
    "handoff",
    "gradient-work",
    "cancellation",
    "retention",
    "owners",
    "tuning",
    "private",
    "large",
    "failure",
];
const POLICIES: [&str; 9] = [
    "upstream",
    "vm",
    "whole",
    "scratch",
    "fixed",
    "pack-zero",
    "pack-entry-cap",
    "pack-byte-cap",
    "default",
];

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    for (case, name) in MEMORY_CASES.iter().enumerate() {
        for policy in 0..8 {
            for small in [true, false] {
                census.insert(
                    &memory((case, policy), (small, true), "memory")?,
                    &format!("memory-{name}"),
                )?;
            }
        }
    }

    for case in [0, 6, 10] {
        for policy in [0, 3, 4, 8] {
            for small in [true, false] {
                for trim in [true, false] {
                    let request = memory((case, policy), (small, trim), "workload-phase-timing")?;
                    census.insert(&request, "workload-phase-change")?;
                    census.insert(&request, "workload-retention")?;
                }
            }
        }
    }

    for (origin, count) in [
        ("workload-ingest-38500000", 9_625_000),
        ("workload-ingest-154000000", 38_500_000),
    ] {
        for small in [true, false] {
            for repetitions in [1, 2] {
                for workers in [1, 4] {
                    let count = if small { 17 } else { count };
                    let ((case_id, operation), ticket, attributes) =
                        handoff_header((origin, count), repetitions, workers);
                    staged_lazy(
                        census,
                        (origin, case_id, operation),
                        (
                            CpuThreading::HelpersAllowed,
                            ticket,
                            attributes,
                            |attributes| handoff_stage(attributes, count),
                        ),
                    )?;
                }
            }
        }
    }

    for processes in [1, 2] {
        for mlp in [false, true] {
            for small in [true, false] {
                for workers in [0, 4] {
                    census.insert(
                        &two_processes((processes, mlp), (small, workers))?,
                        "workload-two-processes",
                    )?;
                }
            }
        }
    }

    Ok(())
}

pub(super) fn memory(
    (case, policy): (usize, usize),
    (small, trim): (bool, bool),
    prefix: &str,
) -> Result<CaseRequest, ValidationError> {
    let workers = if policy == 8 { 0 } else { 1 };
    let family = if prefix == "memory" {
        format!("{}-memory-v1", MEMORY_CASES[case])
    } else {
        format!("{prefix}-{}", MEMORY_CASES[case])
    };

    staged(
        (
            format!(
                "{family}-{}-{}-trim{trim}",
                POLICIES[policy],
                if small { "smoke" } else { "full" }
            ),
            "graph_probe",
        ),
        Stage::new(
            words(&[
                29,
                1,
                case as u32,
                policy as u32,
                u32::from(small),
                u32::from(trim),
                workers,
            ]),
            Fixture::new(vec![], vec![]),
            None,
        ),
        (
            CpuThreading::HelpersAllowed,
            TimingTicket::new(TimingScope::ForwardCold, 1, workers).with_tracking(0),
        ),
    )
}

#[cfg(test)]
pub(super) fn handoff(
    (origin, count): (&str, usize),
    repetitions: u32,
    workers: u32,
) -> Result<CaseRequest, ValidationError> {
    let (identity, ticket, attributes) = handoff_header((origin, count), repetitions, workers);
    staged(
        identity,
        handoff_stage(attributes, count),
        (CpuThreading::HelpersAllowed, ticket),
    )
}

fn handoff_header(
    (origin, count): (&str, usize),
    repetitions: u32,
    workers: u32,
) -> ((String, &'static str), TimingTicket, Vec<u8>) {
    let lifecycle = if repetitions == 1 {
        "first-spawn-join"
    } else {
        "persistent-two"
    };
    (
        (
            format!("{origin}-n{count}-{lifecycle}-w{workers}"),
            "graph_probe",
        ),
        TimingTicket::new(TimingScope::ForwardCold, 1, workers).with_tracking(0),
        words(&[30, 1, count as u32, repetitions, workers]),
    )
}

fn handoff_stage(attributes: Vec<u8>, count: usize) -> Stage {
    Stage::new(
        attributes,
        values_fixture(&[vec![count]], ("f32", 0), false),
        None,
    )
}

pub(super) fn two_processes(
    (processes, mlp): (usize, bool),
    (small, workers): (bool, u32),
) -> Result<CaseRequest, ValidationError> {
    let shapes = if mlp {
        vec![vec![64, 64], vec![64], vec![64, 64], vec![64], vec![64, 64]]
    } else {
        vec![vec![65536], vec![65536]]
    };

    staged(
        (
            format!(
                "workload-two-processes-p{processes}-{}-{}-w{workers}",
                if mlp { "W03-forward" } else { "W11-add65536" },
                if small { "smoke" } else { "full" }
            ),
            if mlp { "graph_probe" } else { "add" },
        ),
        Stage::new(
            if mlp { words(&[28, 1]) } else { vec![] },
            values_fixture(&shapes, ("f32", 0), false),
            None,
        ),
        (
            CpuThreading::HelpersAllowed,
            TimingTicket::new(
                TimingScope::ForwardWarm,
                if small { 2 } else { 1024 },
                workers,
            )
            .with_tracking(0),
        ),
    )
}
