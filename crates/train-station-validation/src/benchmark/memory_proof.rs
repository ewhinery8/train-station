//! Numeric phase trace; pool counters and OS sampling remain with the memory controller.

use train_station::{Runtime, Tensor};

use super::memory::{ensure_trim_kept_live_state, quiesce, run_phase, run_small_workloads};
use super::memory_workload::{CASES, Live, POLICIES, create_runtime, ensure, error};
use crate::ValidationError;
use crate::contract::GraphWords;

pub(crate) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    ensure(
        inputs.is_empty() && words.len() == 7 && words.get(1)? == 1,
        "memory proof requires revision and an empty external input list",
    )?;

    let case = words.get(2)? as usize;
    let policy = words.get(3)? as usize;
    let small = words.get(4)?;
    let live_trim = words.get(5)?;
    let workers = words.get(6)?;

    ensure(
        case < 16
            && policy <= POLICIES.len()
            && small <= 1
            && live_trim <= 1
            && (if policy == POLICIES.len() {
                workers == 0
            } else {
                (1..=4).contains(&workers)
            }),
        "memory proof case, policy or lifecycle is outside frozen controls",
    )?;

    let case = CASES[case];
    let policy = POLICIES.get(policy).copied().unwrap_or("default");

    let runtime = if policy == "default" {
        Runtime::builder()
            .install(train_station::BuiltinCpuProvider)
            .map_err(error)?
            .build()
            .map_err(error)?
    } else {
        create_runtime(policy, workers, case == "private")?
    };

    let weak = std::sync::Arc::downgrade(runtime.pool());
    let executor = std::sync::Arc::downgrade(runtime.cpu_executor());
    let packet =
        runtime.enter(|| lifecycle(&runtime, (case, policy), (small != 0, live_trim != 0)))?;

    drop(runtime);
    ensure(
        weak.upgrade().is_none(),
        "memory proof retained its pool after destruction",
    )?;

    if case == "private" && policy != "default" {
        ensure(
            executor.upgrade().is_none(),
            "memory proof retained its private executor",
        )?;
    }

    Tensor::from_slice(&packet).map_err(error)
}

fn lifecycle(
    runtime: &Runtime,
    experiment: (&str, &str),
    (small, live_trim): (bool, bool),
) -> Result<Vec<f64>, ValidationError> {
    let (case, _) = experiment;
    let mut packet = Vec::new();
    let mut live = Live::setup(case)?;
    observe(&mut packet, 0, &live)?;
    run_phase(runtime, &mut live, experiment)?;
    observe(&mut packet, 1, &live)?;

    if live_trim {
        runtime.trim_memory();
        ensure_trim_kept_live_state(&live, case)?;
    }

    observe(&mut packet, 2, &live)?;
    drop(live);
    packet.extend([3., 0., 0., 0., 0., 0.]);

    let count = if small {
        4
    } else if case == "retention" {
        32768
    } else {
        1024
    };
    run_small_workloads(count)?;

    packet.extend([
        4.,
        count as f64,
        (16 * count) as f64,
        (16 * count) as f64,
        0.,
        0.,
    ]);

    quiesce(runtime)?;
    packet.extend([5., 0., 0., 0., 0., 0.]);

    let mut regrown = Live::setup(case)?;
    run_phase(runtime, &mut regrown, experiment)?;
    observe(&mut packet, 6, &regrown)?;
    drop(regrown);
    quiesce(runtime)?;
    packet.extend([7., 0., 0., 0., 0., 0.]);

    Ok(packet)
}

fn observe(packet: &mut Vec<f64>, phase: u32, live: &Live) -> Result<(), ValidationError> {
    let mut elements = 0usize;
    let mut total = 0.0;

    for output in &live.outputs {
        let values = output.host_read::<f32>().map_err(error)?;
        elements += values.as_ref().len();
        total += values
            .as_ref()
            .iter()
            .map(|&value| f64::from(value))
            .sum::<f64>();
    }

    let mut gradient_elements = 0usize;
    let mut gradient_total = 0.0;
    for input in &live.inputs {
        if let Some(gradient) = input.grad() {
            let values = gradient.host_read::<f32>().map_err(error)?;
            gradient_elements += values.as_ref().len();
            gradient_total += values
                .as_ref()
                .iter()
                .map(|&value| f64::from(value))
                .sum::<f64>();
        }
    }

    packet.extend([
        phase as f64,
        live.outputs.len() as f64,
        elements as f64,
        total,
        gradient_elements as f64,
        gradient_total,
    ]);

    Ok(())
}
