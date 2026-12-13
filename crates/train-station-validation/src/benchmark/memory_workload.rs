//! Frozen bounded CPU lifetimes; policy variants execute identical numeric graphs.
use std::sync::Arc;

use train_station::memory::MemoryPolicy;
use train_station::operation::TensorSpec;
use train_station::ops::{Add, Matmul, Mul};
use train_station::plan::{CompileOptions, Executable, Fusion};
use train_station::runtime::{CpuExecutionOptions, CpuExecutor, TuningMode, TuningPolicy};
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, Tensor, TensorError};

use crate::{ValidationError, ValidationErrorKind};

pub(super) const CASES: &[&str] = &[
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
pub(super) const POLICIES: &[&str] = &[
    "upstream",
    "vm",
    "whole",
    "scratch",
    "fixed",
    "pack-zero",
    "pack-entry-cap",
    "pack-byte-cap",
];
const MIB: usize = 1024 * 1024;

pub(super) fn error(error: TensorError) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Operation, error.to_string())
}

pub(super) fn ensure(condition: bool, message: &str) -> Result<(), ValidationError> {
    if condition {
        Ok(())
    } else {
        Err(ValidationError::new(
            ValidationErrorKind::Operation,
            message,
        ))
    }
}

pub(super) fn create_runtime(
    policy: &str,
    workers: u32,
    private: bool,
) -> Result<Runtime, ValidationError> {
    let options = CpuExecutionOptions::new().with_max_workers(workers);
    let mut builder = configure(Runtime::builder().cpu_execution(options.clone()), policy)?
        .dispatch_trace_limit(32)
        .tuning(TuningPolicy::new().with_mode(TuningMode::Explicit));

    if private {
        builder = builder.cpu_executor(Arc::new(CpuExecutor::isolated(options).map_err(error)?));
    }

    let runtime = builder
        .install(BuiltinCpuProvider)
        .map_err(error)?
        .build()
        .map_err(error)?;
    apply_policy(&runtime, policy);

    Ok(runtime)
}

pub(super) struct Live {
    pub(super) inputs: Vec<Tensor>,
    pub(super) outputs: Vec<Tensor>,
    pub(super) executable: Option<Arc<Executable>>,
}

impl Live {
    pub(super) fn setup(case: &str) -> Result<Self, ValidationError> {
        let mut inputs = fixture(case).import()?;
        let right = inputs.pop().expect("fixture right");
        let left = inputs
            .pop()
            .expect("fixture left")
            .requires_grad(matches!(case, "saved" | "gradient-work" | "cancellation"))
            .map_err(error)?;

        left.eval().map_err(error)?;
        right.eval().map_err(error)?;

        Ok(Self {
            inputs: vec![left, right],
            outputs: Vec::new(),
            executable: None,
        })
    }

    pub(super) fn run(&mut self, runtime: &Runtime, case: &str) -> Result<(), ValidationError> {
        match case {
            "chain" => self.chain()?,
            "fanout" => self.fanout()?,
            "variable" => self.variable()?,
            "saved" => self.saved()?,
            "packed" | "batched" => self.packed(runtime)?,
            "handoff" => self.handoff(runtime)?,
            "gradient-work" | "cancellation" => self.gradient(runtime, case == "gradient-work")?,
            "owners" => owners()?,
            "tuning" => self.tuning(runtime)?,
            "retention" => self.retention()?,
            "failure" => self.failure(runtime)?,
            _ => self.compile_and_run(runtime)?,
        }

        self.verify_outputs(case)?;
        ensure(
            runtime.memory_stats().backing_charge() <= 32 * MIB,
            "memory cap exceeded",
        )
    }

    fn chain(&mut self) -> Result<(), ValidationError> {
        let mut value = self.inputs[0].clone();

        for _ in 0..128 {
            value = value.mul(&self.inputs[1]).map_err(error)?;
        }

        value.eval().map_err(error)?;
        self.outputs.push(value);
        Ok(())
    }

    fn fanout(&mut self) -> Result<(), ValidationError> {
        for _ in 0..16 {
            let value = self.inputs[0].mul(&self.inputs[1]).map_err(error)?;
            value.eval().map_err(error)?;
            self.outputs.push(value);
        }
        Ok(())
    }

    fn variable(&mut self) -> Result<(), ValidationError> {
        for size in [0, 1, 17, 4097, 65536, 31] {
            let input = Tensor::ones(&[size]).map_err(error)?;
            let output = input.mul(&input).map_err(error)?;
            output.eval().map_err(error)?;
            self.outputs.push(output);
        }
        Ok(())
    }

    fn saved(&mut self) -> Result<(), ValidationError> {
        let output = self.inputs[0].mul(&self.inputs[0]).map_err(error)?;
        output.eval().map_err(error)?;

        output
            .sum()
            .and_then(|loss| loss.backward_with(BackwardOptions::new().with_retain(true)))
            .map_err(error)?;

        let grad = self.inputs[0].grad().ok_or_else(|| {
            ValidationError::new(ValidationErrorKind::Operation, "saved gradient absent")
        })?;

        ensure(
            grad.host_read::<f32>()
                .map_err(error)?
                .as_ref()
                .iter()
                .all(|value| *value == 2.0),
            "saved VJP differs from analytic 2*x",
        )?;

        self.outputs.push(output);
        Ok(())
    }

    fn handoff(&self, runtime: &Runtime) -> Result<(), ValidationError> {
        let packet = self.inputs[0].transfer().map_err(error)?;
        let catalog = Arc::clone(runtime.catalog());
        let pool = Arc::clone(runtime.pool());

        std::thread::spawn(move || {
            let shared = Runtime::from_shared(
                catalog,
                pool,
                CpuExecutionOptions::new().with_max_workers(1),
            )
            .map_err(error)?;

            shared.enter(|| {
                let received = packet.receive().map_err(error)?;
                let output = received.mul(&received).map_err(error)?;
                output.eval().map_err(error)?;

                ensure(
                    output
                        .host_read::<f32>()
                        .map_err(error)?
                        .as_ref()
                        .iter()
                        .all(|value| *value == 1.0),
                    "handoff altered a live input",
                )
            })
        })
        .join()
        .map_err(|_| ValidationError::new(ValidationErrorKind::Process, "handoff panicked"))?
    }

    fn tuning(&mut self, runtime: &Runtime) -> Result<(), ValidationError> {
        self.executable = Some(self.compile(runtime)?);

        runtime
            .prepare(
                self.executable.as_ref().expect("compiled"),
                &[&self.inputs[0], &self.inputs[1]],
            )
            .map_err(error)?;
        self.outputs = self.execute_compiled(runtime)?;

        Ok(())
    }

    fn retention(&mut self) -> Result<(), ValidationError> {
        for _ in 0..48 {
            let tensor = Tensor::ones(&[65536]).map_err(error)?;
            self.outputs.push(tensor);
        }
        Ok(())
    }

    fn failure(&mut self, runtime: &Runtime) -> Result<(), ValidationError> {
        let invalid = Tensor::ones(&[3]).map_err(error)?;
        ensure(
            self.inputs[0].mul(&invalid).is_err(),
            "invalid shape unexpectedly succeeded",
        )?;

        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.without_planned_scratch(|| std::panic::panic_any("memory-control-unwind"));
        }));
        ensure(failure.is_err(), "unwind control failed")?;

        self.compile_and_run(runtime)
    }

    fn compile_and_run(&mut self, runtime: &Runtime) -> Result<(), ValidationError> {
        self.executable = Some(self.compile(runtime)?);
        self.outputs = self.execute_compiled(runtime)?;
        Ok(())
    }

    fn execute_compiled(&self, runtime: &Runtime) -> Result<Vec<Tensor>, ValidationError> {
        self.executable
            .as_ref()
            .expect("compiled")
            .run(runtime, &[&self.inputs[0], &self.inputs[1]])
            .map_err(error)
    }

    fn verify_outputs(&self, case: &str) -> Result<(), ValidationError> {
        for output in &self.outputs {
            output.eval().map_err(error)?;
            let expected = if matches!(case, "packed" | "batched") {
                130.0
            } else {
                1.0
            };

            ensure(
                output
                    .host_read::<f32>()
                    .map_err(error)?
                    .as_ref()
                    .iter()
                    .all(|value| *value == expected),
                "memory workload output differs from analytic oracle",
            )?;
        }
        Ok(())
    }

    fn gradient(&mut self, runtime: &Runtime, publish: bool) -> Result<(), ValidationError> {
        let (work, receipt) = Tensor::gradient_work(&[&self.inputs[0]]).map_err(error)?;
        let catalog = Arc::clone(runtime.catalog());
        let pool = Arc::clone(runtime.pool());

        let batch = std::thread::spawn(move || {
            let owner = Runtime::from_shared(
                catalog,
                pool,
                CpuExecutionOptions::new().with_max_workers(1),
            )
            .map_err(error)?;

            owner
                .enter(|| work.run(|inputs| inputs[0].mul(&inputs[0])?.sum()))
                .map_err(error)
        })
        .join()
        .map_err(|_| {
            ValidationError::new(ValidationErrorKind::Process, "gradient worker panicked")
        })??;

        if publish {
            receipt.backward(batch).map_err(error)?;
            let gradient = self.inputs[0].grad().expect("merged gradient");

            ensure(
                gradient
                    .host_read::<f32>()
                    .map_err(error)?
                    .as_ref()
                    .iter()
                    .all(|value| *value == 2.0),
                "gradient handoff differs from analytic derivative",
            )?;
        } else {
            drop(batch);
            drop(receipt);

            ensure(
                self.inputs[0].grad().is_none(),
                "canceled batch published an owner gradient",
            )?;
        }

        self.outputs.push(self.inputs[0].clone());
        Ok(())
    }

    fn compile(&self, runtime: &Runtime) -> Result<Arc<Executable>, ValidationError> {
        let mut builder = Fusion::builder(runtime);
        let inputs = self
            .inputs
            .iter()
            .map(|tensor| {
                builder.input(TensorSpec::new(
                    tensor.dtype().identity(),
                    tensor.layout().clone(),
                    tensor.device().identity(),
                ))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;

        let first = builder.operation(Mul, &inputs).map_err(error)?[0];
        let second = builder.operation(Mul, &[first, inputs[1]]).map_err(error)?[0];

        runtime
            .compile(
                &builder.finish(&[second]).map_err(error)?,
                CompileOptions::new(),
            )
            .map_err(error)
    }

    fn packed(&mut self, runtime: &Runtime) -> Result<(), ValidationError> {
        self.inputs[1] = self.inputs[1].transpose(-2, -1).map_err(error)?;
        self.inputs[1].eval().map_err(error)?;

        let mut builder = Fusion::builder(runtime);
        let inputs = self
            .inputs
            .iter()
            .map(|tensor| {
                builder.input(TensorSpec::new(
                    tensor.dtype().identity(),
                    tensor.layout().clone(),
                    tensor.device().identity(),
                ))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;

        let first = builder
            .operation(Matmul::new(false, false), &inputs)
            .map_err(error)?[0];
        let second = builder
            .operation(Matmul::new(false, false), &inputs)
            .map_err(error)?[0];
        let output = builder.operation(Add, &[first, second]).map_err(error)?[0];
        let fusion = builder.finish(&[output]).map_err(error)?;

        for ordinal in 0..4 {
            if ordinal > 0 {
                let right = Tensor::ones(self.inputs[0].shape())
                    .and_then(|tensor| tensor.transpose(-2, -1))
                    .map_err(error)?;
                right.eval().map_err(error)?;
                self.inputs.push(right);
            }

            let right = if ordinal == 0 {
                1
            } else {
                self.inputs.len() - 1
            };

            for _ in 0..2 {
                self.outputs = fusion
                    .apply(runtime, &[&self.inputs[0], &self.inputs[right]])
                    .map_err(error)?;
                for output in &self.outputs {
                    output.eval().map_err(error)?;
                }
            }
        }

        Ok(())
    }
}

fn owners() -> Result<(), ValidationError> {
    for _ in 0..16 {
        let owner = create_runtime("scratch", 1, false)?;
        owner
            .enter(|| {
                let output = Tensor::ones(&[17])?.mul(&Tensor::ones(&[17])?)?;
                output.eval()?;
                Ok::<(), TensorError>(())
            })
            .map_err(error)?;
    }
    Ok(())
}

pub(super) fn fixture(case: &str) -> crate::Fixture {
    let shape = match case {
        "tiny" => vec![],
        "packed" => vec![65, 65],
        "batched" => vec![2, 65, 65],
        "private" => vec![262144],
        "large" => vec![524288],
        _ => vec![16384],
    };

    crate::developer::structured::timing_fixture(&[shape.clone(), shape], false)
}

pub(crate) fn configure(
    builder: train_station::RuntimeBuilder,
    policy: &str,
) -> Result<train_station::RuntimeBuilder, ValidationError> {
    ensure(POLICIES.contains(&policy), "unknown memory policy")?;

    let cache = if policy == "upstream" { 0 } else { 8 * MIB };
    let packs = match policy {
        "pack-zero" => (0, 0),
        "pack-entry-cap" => (1, MIB),
        "pack-byte-cap" => (8, 32 * 1024),
        _ => (4, MIB),
    };

    Ok(builder
        .host_allocator(if policy == "vm" {
            train_station::memory::HostAllocatorKind::VirtualMemory { min_bytes: 2 * MIB }
        } else {
            train_station::memory::HostAllocatorKind::Global
        })
        .memory_policy(MemoryPolicy::bounded(32 * MIB, cache).map_err(error)?)
        .packed_cache_limits(packs.0, packs.1)
        .plan_cache_limit(8, 2 * MIB))
}

pub(crate) fn apply_policy(runtime: &Runtime, policy: &str) {
    if policy == "upstream" {
        runtime.use_direct_upstream();
    }
    if policy == "fixed" {
        runtime.freeze_memory_retention();
    }
}
