//! Test support for tensor tests: typed builders and forced-team runtimes.

use crate::dtype::Bool;
use crate::execution::Value;
use crate::kernel::DispatchMode;
use crate::ops::scatter::Scatter;
use crate::runtime::{BuiltinCpuProvider, CpuExecutionOptions, Runtime};
use crate::tensor::Tensor;
use crate::{BackwardOptions, ErrorKind};

/// An I64 tensor of `shape`.
pub(crate) fn ints(values: &[i64], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

/// A Bool tensor of `shape`.
pub(crate) fn flags(values: &[bool], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied().map(Bool::from_bool), shape).unwrap()
}

/// An F32 tensor of `shape`.
pub(crate) fn floats(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

/// Bit patterns of an F32 tensor, so `-0` and NaN payloads compare exactly.
pub(crate) fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

/// The address of the realized storage, to tell an in-place write from a copy.
pub(crate) fn pointer(tensor: &Tensor) -> *const u8 {
    Value::realize(tensor.value()).unwrap().as_ptr()
}

/// The generation counter of a leaf tensor's track.
pub(crate) fn generation(tensor: &Tensor) -> u64 {
    match tensor.track() {
        Some(crate::gradtrack::TrackRef::Leaf { generation, .. }) => *generation,
        _ => panic!("expected a leaf"),
    }
}

/// Bit patterns of F32 values, so `-0` and NaN payloads compare exactly.
pub(crate) fn f32_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// An F32 tensor of `shape` that tracks gradients.
pub(crate) fn track(values: &[f32], shape: &[usize]) -> Tensor {
    floats(values, shape).requires_grad(true).unwrap()
}

/// A `Scatter` over `dim`, `index` and `source`.
pub(crate) fn args<'a>(dim: isize, index: &'a Tensor, source: &'a Tensor) -> Scatter<'a> {
    Scatter { dim, index, source }
}

/// Runs backward from `out` with an F32 seed of `shape`.
pub(crate) fn run_backward(out: &Tensor, seed: &[f32], shape: &[usize]) {
    out.backward_with(BackwardOptions {
        seed: Some(floats(seed, shape)),
        retain: false,
    })
    .unwrap();
}

/// A deterministic mask of the given density in percent, never a repeating short period.
pub(crate) fn pattern(len: usize, percent: usize) -> Vec<bool> {
    (0..len)
        .map(|slot| ((slot * 2_654_435_761usize) >> 7) % 100 < percent)
        .collect()
}

/// A runtime that forces `schedule` on `workers` workers for `kernel`.
///
/// The adjoint schedules follow the same forced names, so a backward pass on
/// this runtime runs on the same team size.
pub(crate) fn forced(kernel: &str, schedule: &str, workers: u32) -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (schedule, workers),
        ))
        .build()
        .unwrap()
}

/// The widest team a CPU client that asks for four workers is granted on this host.
///
/// The process admission budget holds one worker per logical CPU, so a host with three CPUs
/// (a macOS ARM64 runner) grants three, and a forced schedule wider than the grant is
/// ineligible. Without `parallel` no width is filtered: the tests already run those teams
/// serially or expect them to be refused.
pub(crate) fn team_limit() -> u32 {
    if !cfg!(feature = "parallel") {
        return u32::MAX;
    }

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .build()
        .unwrap();

    runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client()) as u32
}

/// The team sizes a forced schedule can name on this build and host: serial, plus 2 and 4 with
/// `parallel` where [`team_limit`] grants them.
pub(crate) fn teams() -> Vec<(&'static str, u32)> {
    let mut teams = vec![("serial-scalar-cleanup", 1)];

    if cfg!(feature = "parallel") {
        let limit = team_limit();
        teams.extend(
            [("team2-scalar-cleanup", 2), ("team4-scalar-cleanup", 4)]
                .into_iter()
                .filter(|&(_, workers)| workers <= limit),
        );
    }

    teams
}

/// The worker counts `kernel` lists for `inputs` and `output` under a limit of four workers.
pub(crate) fn listed_workers<K: crate::kernel::Kernel>(
    kernel: &K,
    attributes: &K::Attributes,
    operands: (&[&Tensor], &Tensor),
) -> Vec<u32> {
    use crate::kernel::{ConfigurationQuery, KernelSignature};
    use crate::operation::TensorSpec;

    let (inputs, output) = operands;
    let specs: Vec<_> = inputs
        .iter()
        .map(|tensor| TensorSpec {
            dtype: tensor.dtype().identity(),
            layout: tensor.layout(),
            device: crate::runtime::CPU_DEVICE,
        })
        .collect();

    let outputs = [TensorSpec {
        dtype: output.dtype().identity(),
        layout: output.layout(),
        device: crate::runtime::CPU_DEVICE,
    }];

    let signature = KernelSignature {
        inputs: &specs,
        outputs: &outputs,
        numerics: crate::operation::Numerics::STRICT,
    };

    kernel
        .configurations(attributes, ConfigurationQuery::new(signature, None, 4))
        .as_slice()
        .iter()
        .map(|configuration| configuration.resources().workers())
        .collect()
}

/// Asserts an index error and returns its message.
pub(crate) fn index_message(error: crate::TensorError) -> String {
    assert_eq!(error.kind(), ErrorKind::Index, "{}", error.message());
    error.message().to_owned()
}

fn ravel(coords: &[usize], shape: &[usize]) -> usize {
    coords
        .iter()
        .zip(shape)
        .fold(0, |flat, (&coord, &extent)| flat * extent + coord)
}

fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0; shape.len()];

    for axis in (0..shape.len()).rev() {
        coords[axis] = flat % shape[axis];
        flat /= shape[axis];
    }

    coords
}

/// One scatter written element by element from the definition, for the test
/// oracle: the target, the index (I64 values and shape) and the source (values and
/// shape), all row-major and at least one axis.
pub(crate) struct NaiveScatter<'a> {
    pub shape: &'a [usize],
    pub dim: usize,
    pub index: (&'a [i64], &'a [usize]),
    pub source: (&'a [f32], &'a [usize]),
}

impl NaiveScatter<'_> {
    /// Destination and source row-major positions of each index position, in order.
    fn pairs(&self) -> Vec<(usize, usize)> {
        let (values, index_shape) = self.index;
        (0..values.len())
            .map(|flat| {
                let mut coords = unravel(flat, index_shape);
                let source = ravel(&coords, self.source.1);
                coords[self.dim] = values[flat] as usize;
                (ravel(&coords, self.shape), source)
            })
            .collect()
    }

    /// The written tensor: the last logical write wins, or writes add in order.
    pub(crate) fn forward(&self, base: &[f32], add: bool) -> Vec<f32> {
        let mut out = base.to_vec();

        for (destination, source) in self.pairs() {
            if add {
                out[destination] += self.source.0[source];
            } else {
                out[destination] = self.source.0[source];
            }
        }

        out
    }

    /// `(base gradient, source gradient)` for a cotangent of the target's shape.
    ///
    /// Assignment: the base gradient is zero at every written slot and the source
    /// gradient is the slot's cotangent for the last writer only. Addition: the
    /// base gradient is the cotangent and every writer receives it.
    pub(crate) fn gradients(&self, cotangent: &[f32], add: bool) -> (Vec<f32>, Vec<f32>) {
        let pairs = self.pairs();
        let mut base = cotangent.to_vec();
        let mut source = vec![0.0; self.source.0.len()];

        for (at, &(destination, position)) in pairs.iter().enumerate() {
            let last = pairs[at + 1..]
                .iter()
                .all(|&(later, _)| later != destination);
            if add {
                source[position] = cotangent[destination];
            } else {
                base[destination] = 0.0;
                if last {
                    source[position] = cotangent[destination];
                }
            }
        }

        (base, source)
    }
}

/// A runtime limited to one worker that is told to run `kernel` on a team of four: the
/// dispatch cannot launch the schedule, so a call fails before any rank runs.
pub(crate) fn unlaunchable(kernel: &str) -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_mode(DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            ("team4-scalar-cleanup", 4),
        ))
        .build()
        .unwrap()
}
