//! Capacity-one producer/trainer protocol. Acknowledgement follows the last tensor drop.

use std::sync::{Arc, mpsc::sync_channel};

use train_station::memory::MemoryPolicy;
use train_station::runtime::CpuExecutionOptions;
use train_station::{Runtime, Tensor};

use super::memory_workload::{ensure, error};
use crate::ValidationError;
use crate::contract::GraphWords;

pub(crate) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    ensure(
        words.len() == 5 && words.get(1)? == 1,
        "handoff revision or fields differ",
    )?;

    let count = words.get(2)? as usize;
    let repetitions = words.get(3)?;
    let workers = words.get(4)?;

    ensure(
        matches!(count, 17 | 9_625_000 | 38_500_000)
            && matches!(repetitions, 1 | 2)
            && matches!(workers, 1 | 4),
        "handoff count, lifecycle or worker control differs",
    )?;

    let [input] = inputs else {
        return Err(ValidationError::setup(
            "handoff requires immutable raw source",
        ));
    };

    ensure(
        input.shape() == [count] && input.dtype().name() == "f32",
        "handoff source dtype or count differs",
    )?;

    let raw = input.to_vec::<f32>().map_err(error)?;
    let packet = run(raw, (repetitions, workers))?;
    Tensor::from_slice(&packet).map_err(error)
}

fn run(raw: Vec<f32>, (repetitions, workers): (u32, u32)) -> Result<Vec<f64>, ValidationError> {
    let policy = crate::worker::experiment_controls::handoff_memory_policy();
    let count = raw.len();
    let expected: f64 = raw.iter().map(|&value| f64::from(value)).sum();
    let scale: f64 = raw.iter().map(|value| f64::from(value.abs())).sum();
    let runtime = runtime_for_handoff(workers, policy)?;
    let catalog = Arc::clone(runtime.catalog());
    let pool = Arc::clone(runtime.pool());
    let (sender, receiver) = sync_channel(1);
    let (acknowledge, acknowledged) = sync_channel(0);

    let producer = std::thread::spawn(move || {
        let owner = Runtime::from_shared(
            catalog,
            pool,
            CpuExecutionOptions::new().with_max_workers(workers),
        )
        .map_err(error)?;

        owner.enter(|| {
            for _ in 0..repetitions {
                let mut source = raw.clone();
                let owned = Tensor::from_slice(&source).map_err(error)?;
                source.fill(f32::NAN);
                drop(source);

                let transfer = owned.transfer().map_err(error)?;
                drop(owned);

                sender
                    .send(transfer)
                    .map_err(|_| ValidationError::process("trainer stopped before receive"))?;
                acknowledged.recv().map_err(|_| {
                    ValidationError::process("trainer omitted release acknowledgement")
                })?;
            }

            Ok::<(), ValidationError>(())
        })
    });

    let mut packet = Vec::new();
    let result = runtime.enter(|| {
        for ordinal in 0..repetitions {
            let transfer = receiver
                .recv()
                .map_err(|_| ValidationError::process("producer stopped before send"))?;
            let owned = transfer.receive().map_err(error)?;
            let output = owned.sum().map_err(error)?;
            let value = f64::from(output.to_vec::<f32>().map_err(error)?[0]);

            ensure(
                (value - expected).abs() <= 8.0 * f64::from(f32::EPSILON) * scale.max(1.0),
                "handoff Sum differs from immutable host-byte oracle",
            )?;

            drop(output);
            drop(owned);
            acknowledge
                .send(())
                .map_err(|_| ValidationError::process("producer stopped before acknowledgement"))?;

            packet.extend([ordinal as f64, count as f64, value, 1.0]);
        }

        Ok::<(), ValidationError>(())
    });

    // Disconnect both ends before joining, including a failed trainer's path.
    drop(acknowledge);
    drop(receiver);

    let joined = producer
        .join()
        .map_err(|_| ValidationError::process("handoff producer panicked"))?;

    result?;
    joined?;
    drop(runtime);

    Ok(packet)
}

fn runtime_for_handoff(
    workers: u32,
    policy: Option<MemoryPolicy>,
) -> Result<Runtime, ValidationError> {
    let builder =
        Runtime::builder().cpu_execution(CpuExecutionOptions::new().with_max_workers(workers));
    let builder = if let Some(policy) = policy {
        builder.memory_policy(policy)
    } else {
        builder
    };

    let runtime = builder
        .install(train_station::BuiltinCpuProvider)
        .map_err(error)?
        .build()
        .map_err(error)?;

    if policy.is_some() {
        runtime.freeze_memory_retention();
    }

    Ok(runtime)
}

#[cfg(test)]
mod tests;
