//! Shared rig of the generated-fusion tests: a CUDA runtime with the fused provider, chain
//! definitions, an independent bit-level oracle and bit views of tensors.
#![allow(dead_code)]
use std::sync::Arc;
use train_station::cuda::{
    Artifact, CudaFusedProvider, CudaProbe, CudaProvider, FusedOptions, FusedProbe,
};
use train_station::kernel::DispatchMode;
use train_station::ops::{Add, Mul};
use train_station::plan::{CompileLimits, CompileOptions, Dimension, Fusion, Slot, Specialization};
use train_station::runtime::{
    CPU_DEVICE, CpuExecutionOptions, CpuThreading, DeviceIdentity, TuningMode, TuningPolicy,
};
use train_station::{BuiltinCpuProvider, F32_DTYPE, Runtime, Tensor};

pub const LABEL: &str = "fused-acceptance";
/// Quiet bit of an F32 NaN and the default NaN of an invalid operation.
pub const QUIET: u32 = 0x0040_0000;
pub const DEFAULT_NAN: u32 = 0xffc0_0000;

/// Every class of operand bits that selects a distinct NaN, sign or subnormal path.
pub const SPECIALS: [u32; 14] = [
    0x0000_0000,
    0x8000_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x0000_0001,
    0x8000_0001,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0001,
    0xffc0_0002,
    0x7f80_0001,
    0xff80_0003,
    0x7fc0_0000,
    0xffc0_0000,
];
/// Largest and smallest normals join the table so overflow and underflow rounding are hit.
pub const EXTREMES: [u32; 4] = [0x7f7f_ffff, 0xff7f_ffff, 0x0080_0000, 0x8080_0000];

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Op {
    Add,
    Mul,
}

/// One node: the operation and the external operand beside the previous result, which sits
/// on the left unless `flipped`. The first node reads externals 0 and 1.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    pub op: Op,
    pub flipped: bool,
}

pub const fn step(op: Op) -> Step {
    Step { op, flipped: false }
}

/// `(x + y) * z`.
pub const HEADLINE: &[Step] = &[step(Op::Add), step(Op::Mul)];
/// `(x * y) + z`: the contraction control (an fma would fuse this pair).
pub const MUL_ADD: &[Step] = &[step(Op::Mul), step(Op::Add)];
/// `((x * y) * z) + w`.
pub const MUL_MUL_ADD: &[Step] = &[step(Op::Mul), step(Op::Mul), step(Op::Add)];
/// `z * (x + y)`: the previous result is the right operand.
pub const FLIPPED: &[Step] = &[
    step(Op::Add),
    Step {
        op: Op::Mul,
        flipped: true,
    },
];

pub const fn operands(steps: &[Step]) -> usize {
    steps.len() + 1
}

/// The chain over `device` inputs with runtime labels `0..rank`.
pub fn chain(runtime: &Runtime, device: DeviceIdentity, (rank, steps): (usize, &[Step])) -> Fusion {
    let dimensions: Vec<Dimension> = (0..rank)
        .map(|axis| Dimension::Runtime(axis as u32))
        .collect();
    let mut builder = Fusion::builder(runtime);
    let inputs: Vec<Slot> = (0..operands(steps))
        .map(|_| {
            builder
                .input_dimensions((F32_DTYPE.identity(), device), &dimensions)
                .unwrap()
        })
        .collect();

    let mut value = None;
    for (index, step) in steps.iter().enumerate() {
        let pair = match value {
            None => [inputs[0], inputs[1]],
            Some(previous) if step.flipped => [inputs[index + 1], previous],
            Some(previous) => [previous, inputs[index + 1]],
        };

        value = Some(match step.op {
            Op::Add => builder.operation(Add, &pair).unwrap()[0],
            Op::Mul => builder.operation(Mul, &pair).unwrap()[0],
        });
    }
    builder.finish(&[value.unwrap()]).unwrap()
}

/// One strict operation from the bit patterns: a computed NaN is the first NaN operand in
/// (left, right) order with the quiet bit set, otherwise the default NaN.
pub fn rule(op: Op, left: u32, right: u32) -> u32 {
    let (first, second) = (f32::from_bits(left), f32::from_bits(right));
    let result = match op {
        Op::Add => first + second,
        Op::Mul => first * second,
    };

    if !result.is_nan() {
        result.to_bits()
    } else if first.is_nan() {
        left | QUIET
    } else if second.is_nan() {
        right | QUIET
    } else {
        DEFAULT_NAN
    }
}

/// The chain evaluated element by element from bit patterns, rounding once per node.
pub fn expected(steps: &[Step], values: &[u32]) -> u32 {
    let mut value = rule(steps[0].op, values[0], values[1]);

    for (index, step) in steps.iter().enumerate().skip(1) {
        let external = values[index + 1];
        value = if step.flipped {
            rule(step.op, external, value)
        } else {
            rule(step.op, value, external)
        };
    }

    value
}

pub struct Rig {
    pub runtime: Runtime,
    pub device: train_station::DeviceInstance,
    pub probe: Arc<FusedProbe>,
    pub provider: CudaProvider,
}

/// A runtime with the CUDA provider and the fused provider (block and width as given).
pub fn rig(options: FusedOptions, mode: DispatchMode) -> Rig {
    rig_with_cache(options, mode, 64)
}

/// As [`rig`], with a plan cache of `entries` compiled artifacts.
pub fn rig_with_cache(options: FusedOptions, mode: DispatchMode, entries: usize) -> Rig {
    rig_serving((options, mode, None), entries, None)
}

/// As [`rig`], with the fused provider serving from `artifact` when it matches.
pub fn rig_artifact(options: FusedOptions, artifact: Artifact) -> Rig {
    rig_serving(
        (options, DispatchMode::automatic(), None),
        64,
        Some(artifact),
    )
}

/// One ordinary-launch schedule, with native completion/launch counters for the context.
pub fn observed_rig(probe: Arc<CudaProbe>) -> Rig {
    rig_serving((single(), DispatchMode::automatic(), Some(probe)), 64, None)
}

fn rig_serving(
    (options, mode, probe): (FusedOptions, DispatchMode, Option<Arc<CudaProbe>>),
    entries: usize,
    artifact: Option<Artifact>,
) -> Rig {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(mode)
        .dispatch_trace_limit(256)
        .plan_cache_limit(entries, 8 * 1024 * 1024)
        .install(BuiltinCpuProvider)
        .unwrap();

    if probe.is_some() {
        builder = builder.tuning(TuningPolicy::new().with_mode(TuningMode::Disabled));
    }

    let provider = match probe {
        Some(probe) => CudaProvider::try_new_with_probe(0, LABEL, probe),
        None => CudaProvider::try_new(0, LABEL),
    }
    .unwrap();
    let device = provider.install_device(&mut builder).unwrap();
    let probe = FusedProbe::new();
    let mut fused = CudaFusedProvider::try_new(&provider)
        .unwrap()
        .options(options)
        .unwrap()
        .with_probe(Arc::clone(&probe));

    if let Some(artifact) = artifact {
        fused = fused.with_artifact(artifact);
    }

    let runtime = builder.install(fused).unwrap().build().unwrap();
    Rig {
        runtime,
        device,
        probe,
        provider,
    }
}

/// One default schedule and one module: the lifecycle tests count modules and launches.
pub fn single() -> FusedOptions {
    FusedOptions::new().with_candidates(false)
}

pub fn single_rig() -> Rig {
    rig(single(), DispatchMode::automatic())
}

pub fn default_rig() -> Rig {
    rig(FusedOptions::new(), DispatchMode::automatic())
}

/// Serves every size, with a shape variant and optional exact layouts.
pub fn served(min_elements: usize) -> CompileOptions {
    CompileOptions::new()
        .limits(CompileLimits {
            min_elements,
            ..CompileLimits::DEFAULT
        })
        .specialize(Specialization::Shape)
}

pub fn on(device: &train_station::DeviceInstance, raw: &[u32]) -> Tensor {
    Tensor::from_iter(raw.iter().map(|&value| f32::from_bits(value)), &[raw.len()])
        .unwrap()
        .to_device(device)
        .unwrap()
}

/// The F32 values of `tensor`, read back through the CPU device.
pub fn values(tensor: &Tensor, runtime: &Runtime) -> Vec<f32> {
    tensor
        .to_device(runtime.cpu_device().unwrap())
        .unwrap()
        .host_read::<f32>()
        .unwrap()
        .as_ref()
        .to_vec()
}

pub fn bits(tensor: &Tensor, runtime: &Runtime) -> Vec<u32> {
    values(tensor, runtime)
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// The CPU definition of the same chain, applied through core's interpreted fusion.
pub fn cpu_bits(rig: &Rig, steps: &[Step], columns: &[&[u32]]) -> Vec<u32> {
    let definition = chain(&rig.runtime, CPU_DEVICE, (1, steps));
    let compiled = rig
        .runtime
        .compile(&definition, CompileOptions::new())
        .unwrap();

    let tensors: Vec<Tensor> = columns
        .iter()
        .map(|column| {
            Tensor::from_iter(
                column.iter().map(|&value| f32::from_bits(value)),
                &[column.len()],
            )
            .unwrap()
        })
        .collect();
    let refs: Vec<&Tensor> = tensors.iter().collect();
    bits(&compiled.apply(&refs).unwrap()[0], &rig.runtime)
}

/// Columns of `count` rows drawn cyclically from the special tables, offset by `salt`.
pub fn columns(operands: usize, count: usize, salt: usize) -> Vec<Vec<u32>> {
    let all: Vec<u32> = SPECIALS.iter().chain(&EXTREMES).copied().collect();
    (0..operands)
        .map(|column| {
            (0..count)
                .map(|row| {
                    let mix = row
                        .wrapping_mul(2654435761usize >> 3)
                        .wrapping_add(column * 7 + salt);

                    if row % 3 == 0 {
                        all[(row / 3 + column * 5 + salt) % all.len()]
                    } else {
                        // Finite smooth values that keep rounding visible.
                        ((mix % 9973) as f32 * 0.37 - 1800.0).to_bits()
                    }
                })
                .collect()
        })
        .collect()
}

/// The 14 x 14 x 14 special triples as three equal columns.
pub fn triples() -> [Vec<u32>; 3] {
    let mut out: [Vec<u32>; 3] = Default::default();

    for x in SPECIALS {
        for y in SPECIALS {
            for z in SPECIALS {
                for (column, value) in out.iter_mut().zip([x, y, z]) {
                    column.push(value);
                }
            }
        }
    }

    out
}

/// Equality of bit vectors that reports the first differing row instead of both vectors.
pub fn assert_same(got: &[u32], want: &[u32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");

    if let Some(row) = (0..got.len()).find(|&row| got[row] != want[row]) {
        panic!(
            "{what}: row {row} got {:#010x} want {:#010x}",
            got[row], want[row]
        );
    }
}

/// Vector entry used when aligned and at least one full thread exists.
pub fn width_for(options: FusedOptions, take: usize, aligned: bool) -> u32 {
    if options.width() > 1 && take >= options.width() as usize && aligned {
        options.width()
    } else {
        1
    }
}
