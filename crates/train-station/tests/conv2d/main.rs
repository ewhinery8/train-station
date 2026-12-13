//! `conv2d` F32 contract on the public API, with the shared definition and runtimes: forward
//! values are in `forward`, operand storage in `layout`, refusals and late state in `refusal` and
//! gradients in `gradient`.
//!
//! The expected values are written from the definition the kernels document: an ascending
//! `(channel, tap row, tap column)` fused multiply-add chain from `+0` over the zero-padded input,
//! then one separately rounded bias add (not a LibTorch claim; the validation family judges the
//! reference).
mod forward;
mod gradient;
mod layout;
mod refusal;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, ConvOptions, ConvPadding, Runtime, Tensor};

/// NaN payloads of both signs, both infinities, both zeros, a subnormal and finite values.
const SPECIAL: [u32; 10] = [
    0x7fc12345,
    0xff812345,
    0x7f800000,
    0xff800000,
    0,
    0x8000_0000,
    1,
    0x3f80_0000,
    0xc049_0fdb,
    0x7f7f_ffff,
];

/// Kernel names of one operation with the host feature each needs, scalar first.
fn forced_kernels(prefix: &str, host: CpuFeatures) -> Vec<String> {
    let mut kernels = vec![format!("{prefix}_cpu_scalar")];

    for (suffix, available) in [
        ("avx2", host.avx2() && host.fma()),
        ("avx512", host.avx512f() && host.fma()),
    ] {
        if available {
            kernels.push(format!("{prefix}_cpu_{suffix}"));
        }
    }

    kernels
}

/// A runtime that runs `dispatch` with `workers` available to the call.
fn runtime_with(dispatch: DispatchMode, workers: u32) -> Runtime {
    Runtime::builder()
        .fusion(false)
        .cpu_features(CpuFeatures::detect())
        .dispatch_mode(dispatch)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

/// One runtime per dispatch of `prefix`: the automatic choice and the forced scalar kernel at
/// worker budgets 1 and 4, and each host-available packed kernel under its serial, two-worker
/// and four-worker schedules when helpers are compiled (a packed kernel is only admitted by a
/// named schedule on small shapes).
fn runtimes(prefix: &str) -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut runtimes = Vec::new();
    // A host with fewer than four CPUs grants no team of four.
    let probe = runtime_with(DispatchMode::automatic(), 4);
    let granted = probe.cpu_executor().client_worker_limit(probe.cpu_client()) as u32;

    for workers in [1, 4] {
        runtimes.push(runtime_with(DispatchMode::automatic(), workers));
        runtimes.push(runtime_with(
            DispatchMode::force(format!("{prefix}_cpu_scalar"), "1.0.0"),
            workers,
        ));
    }

    for (isa, available) in [
        ("avx2", host.avx2() && host.fma()),
        ("avx512", host.avx512f() && host.fma()),
    ] {
        if !available {
            continue;
        }
        for (schedule, workers) in [("serial", 1), ("team2", 2), ("team4", 4)] {
            if workers > 1 && (!cfg!(feature = "parallel") || workers > granted) {
                continue;
            }
            runtimes.push(runtime_with(
                DispatchMode::force_schedule(
                    (&format!("{prefix}_cpu_{isa}"), "1.0.0"),
                    (&format!("conv-{schedule}-{isa}"), workers),
                ),
                workers,
            ));
        }
    }

    runtimes
}

fn assert_schedule(runtime: &Runtime, prefix: &str) {
    let paths = runtime.selected_paths();
    let kernel_prefix = format!("{prefix}_cpu_");
    let paths: Vec<_> = paths
        .iter()
        .filter(|path| path.name.starts_with(&kernel_prefix))
        .collect();

    assert!(!paths.is_empty(), "{prefix} did not execute");
    let mode = runtime.dispatch_mode();
    let limit = runtime
        .cpu_executor()
        .client_worker_limit(runtime.cpu_client());

    for path in paths {
        assert!(path.workers() as usize <= limit);
        if let Some(name) = mode.forced_name() {
            assert_eq!(path.name, name);
            assert_eq!(path.version, "1.0.0");
        }
        if let Some(name) = mode.forced_configuration() {
            assert_eq!(path.configuration().name(), name);
            assert_eq!(path.configuration().version(), "1.0.0");
            assert_eq!(Some(path.workers()), mode.forced_workers());
        }
    }
}

/// The narrow-panel serial schedule of each packed kernel, admitted only once `K` exceeds 64.
fn narrow_panel_runtimes(prefix: &str) -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut runtimes = Vec::new();

    for (isa, available) in [
        ("avx2", host.avx2() && host.fma()),
        ("avx512", host.avx512f() && host.fma()),
    ] {
        if available {
            runtimes.push(runtime_with(
                DispatchMode::force_schedule(
                    (&format!("{prefix}_cpu_{isa}"), "1.0.0"),
                    (&format!("conv-serial-{isa}-k64"), 1),
                ),
                1,
            ));
        }
    }

    runtimes
}

fn special(index: usize) -> f32 {
    f32::from_bits(SPECIAL[index % SPECIAL.len()])
}

fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

/// Deterministic finite values with full mantissas, so rounding differences show.
fn finite(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);

    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1 << 23) as f32) * 4.0 - 2.0
        })
        .collect()
}

fn count(shape: &[usize]) -> usize {
    shape.iter().product()
}

/// Bit equality, except that two NaNs agree: the payload of a propagated NaN is not specified.
fn same(got: u32, want: u32) -> bool {
    got == want || (f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan())
}

fn assert_bits(label: &str, actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            same(got, want),
            "{label}: element {index}: got {got:#010x}, expected {want:#010x}"
        );
    }
}

/// The resolved extents of one axis: `(left padding, output length)`.
fn spatial(
    (length, kernel): (usize, usize),
    options: &ConvOptions<2>,
    axis: usize,
) -> (usize, usize) {
    let effective = (kernel - 1) * options.dilation()[axis] + 1;
    let (left, right) = match options.padding() {
        ConvPadding::Zeros(pad) => (pad[axis], pad[axis]),
        ConvPadding::Valid => (0, 0),
        ConvPadding::Same => ((effective - 1) / 2, effective / 2),
    };

    (
        left,
        (length + left + right - effective) / options.stride()[axis] + 1,
    )
}

/// One conv2d call: logical row-major values, `[N, C, H, W]` or unbatched `[C, H, W]` input and a
/// `[Co, C / groups, Kh, Kw]` weight.
#[derive(Clone)]
struct Problem {
    input: (Vec<usize>, Vec<f32>),
    weight: (Vec<usize>, Vec<f32>),
    bias: Option<Vec<f32>>,
    options: ConvOptions<2>,
}

/// The extents a problem resolves to; spatial entries are `[rows, columns]`.
struct Extents {
    batch: usize,
    channels: usize,
    size: [usize; 2],
    outputs: usize,
    per_group: usize,
    kernel: [usize; 2],
    left: [usize; 2],
    out_size: [usize; 2],
}

impl Extents {
    /// The input value at `[plane, row, column]`, where `plane` counts batch and channel: the
    /// padding is a literal `+0`.
    fn padded(&self, input: &[f32], at: [isize; 3]) -> f32 {
        if (0..self.size[0] as isize).contains(&at[1])
            && (0..self.size[1] as isize).contains(&at[2])
        {
            input[(at[0] as usize * self.size[0] + at[1] as usize) * self.size[1] + at[2] as usize]
        } else {
            0.0
        }
    }
}

impl Problem {
    fn tensors(&self) -> (Tensor, Tensor, Option<Tensor>) {
        let bias = self
            .bias
            .as_ref()
            .map(|values| float_tensor(values, &[values.len()]));
        (
            float_tensor(&self.input.1, &self.input.0),
            float_tensor(&self.weight.1, &self.weight.0),
            bias,
        )
    }

    fn extents(&self) -> Extents {
        let rank = self.input.0.len();
        let size = [self.input.0[rank - 2], self.input.0[rank - 1]];
        let kernel = [self.weight.0[2], self.weight.0[3]];
        let rows = spatial((size[0], kernel[0]), &self.options, 0);
        let columns = spatial((size[1], kernel[1]), &self.options, 1);

        Extents {
            batch: if rank == 4 { self.input.0[0] } else { 1 },
            channels: self.input.0[rank - 3],
            size,
            outputs: self.weight.0[0],
            per_group: self.weight.0[1],
            kernel,
            left: [rows.0, columns.0],
            out_size: [rows.1, columns.1],
        }
    }

    /// The published output channels: a zero-channel input yields no output channels.
    fn out_channels(&self) -> usize {
        if self.extents().channels == 0 {
            0
        } else {
            self.weight.0[0]
        }
    }

    /// The output shape and the bits written from the definition.
    fn expected(&self) -> (Vec<usize>, Vec<u32>) {
        let extents = self.extents();
        let channels_out = self.out_channels();
        let outputs_per_group = extents.outputs / self.options.groups();
        let mut values = Vec::new();

        for batch in 0..extents.batch {
            for output in 0..channels_out {
                let group = output / outputs_per_group;
                for row in 0..extents.out_size[0] {
                    for column in 0..extents.out_size[1] {
                        let mut accumulator = 0.0f32;
                        for channel in 0..extents.per_group {
                            for tap_row in 0..extents.kernel[0] {
                                for tap_column in 0..extents.kernel[1] {
                                    let at = [
                                        (row * self.options.stride()[0]
                                            + tap_row * self.options.dilation()[0])
                                            as isize
                                            - extents.left[0] as isize,
                                        (column * self.options.stride()[1]
                                            + tap_column * self.options.dilation()[1])
                                            as isize
                                            - extents.left[1] as isize,
                                    ];
                                    let plane = batch * extents.channels
                                        + group * extents.per_group
                                        + channel;
                                    let x = extents
                                        .padded(&self.input.1, [plane as isize, at[0], at[1]]);
                                    let w = self.weight.1[((output * extents.per_group + channel)
                                        * extents.kernel[0]
                                        + tap_row)
                                        * extents.kernel[1]
                                        + tap_column];
                                    accumulator = x.mul_add(w, accumulator);
                                }
                            }
                        }
                        if let Some(bias) = &self.bias {
                            accumulator += bias[output];
                        }
                        values.push(accumulator.to_bits());
                    }
                }
            }
        }

        let mut shape = vec![channels_out, extents.out_size[0], extents.out_size[1]];
        if self.input.0.len() == 4 {
            shape.insert(0, extents.batch);
        }

        (shape, values)
    }
}

fn assert_outputs(label: &str, output: &Tensor, expected: &(Vec<usize>, Vec<u32>)) {
    assert_eq!(output.shape(), expected.0.as_slice(), "{label}: shape");
    assert_bits(label, &bits(output), &expected.1);
}

fn assert_problem(label: &str, problem: &Problem) {
    let (input, weight, bias) = problem.tensors();
    let output = input
        .conv2d(&weight, bias.as_ref(), problem.options)
        .unwrap();
    assert_outputs(label, &output, &problem.expected());
}

#[allow(clippy::too_many_arguments)] // The four fields of `ConvOptions<2>`, as the call sites read them.
const fn options(
    stride: [usize; 2],
    padding: ConvPadding<2>,
    dilation: [usize; 2],
    groups: usize,
) -> ConvOptions<2> {
    ConvOptions::new()
        .with_stride(stride)
        .with_padding(padding)
        .with_dilation(dilation)
        .with_groups(groups)
}

const DEFAULT: ConvOptions<2> = options([1, 1], ConvPadding::Valid, [1, 1], 1);

/// `(input shape, weight shape, has bias, options)`.
type Form = (&'static [usize], &'static [usize], bool, ConvOptions<2>);

const FORMS: [Form; 26] = [
    (&[1, 1, 3, 3], &[1, 1, 1, 1], false, DEFAULT),
    (&[2, 3, 6, 7], &[4, 3, 3, 3], true, DEFAULT),
    (&[3, 6, 7], &[4, 3, 3, 3], true, DEFAULT),
    (
        &[3, 6, 7],
        &[4, 3, 3, 3],
        false,
        options([2, 1], ConvPadding::Valid, [1, 1], 1),
    ),
    (
        &[2, 3, 8, 9],
        &[4, 3, 3, 3],
        true,
        options([1, 1], ConvPadding::Zeros([2, 1]), [2, 1], 1),
    ),
    (
        &[2, 4, 6, 7],
        &[6, 2, 3, 3],
        true,
        options([1, 1], ConvPadding::Zeros([1, 1]), [1, 1], 2),
    ),
    (
        &[2, 4, 6, 7],
        &[8, 1, 3, 3],
        true,
        options([2, 2], ConvPadding::Zeros([1, 1]), [1, 1], 4),
    ),
    (
        &[2, 3, 6, 7],
        &[5, 3, 4, 3],
        true,
        options([1, 1], ConvPadding::Same, [1, 1], 1),
    ),
    (
        &[2, 3, 6, 7],
        &[5, 3, 3, 3],
        false,
        options([1, 1], ConvPadding::Same, [2, 2], 1),
    ),
    (&[1, 2, 5, 5], &[3, 2, 5, 5], true, DEFAULT),
    (
        &[1, 2, 2, 3],
        &[3, 2, 1, 1],
        true,
        options([1, 1], ConvPadding::Zeros([5, 4]), [1, 1], 1),
    ),
    (
        &[1, 2, 5, 5],
        &[3, 2, 3, 3],
        true,
        options([7, 7], ConvPadding::Valid, [1, 1], 1),
    ),
    (&[0, 3, 6, 7], &[4, 3, 3, 3], true, DEFAULT),
    (
        &[0, 3, 6, 7],
        &[4, 3, 3, 3],
        false,
        options([1, 1], ConvPadding::Zeros([1, 1]), [1, 1], 1),
    ),
    (&[2, 0, 6, 7], &[4, 0, 3, 3], true, DEFAULT),
    (
        &[2, 0, 6, 7],
        &[4, 0, 3, 3],
        false,
        options([1, 1], ConvPadding::Valid, [1, 1], 2),
    ),
    (&[1, 65, 11, 13], &[33, 65, 1, 1], true, DEFAULT),
    (&[1, 129, 5, 7], &[35, 129, 3, 3], true, DEFAULT),
    (&[1, 17, 5, 7], &[513, 17, 1, 1], true, DEFAULT),
    (
        &[2, 129, 6, 7],
        &[35, 129, 3, 3],
        false,
        options([2, 2], ConvPadding::Zeros([1, 1]), [1, 1], 1),
    ),
    (
        &[1, 6, 9, 11],
        &[12, 2, 3, 2],
        true,
        options([2, 3], ConvPadding::Zeros([3, 2]), [3, 2], 3),
    ),
    (&[1, 1, 1, 1], &[1, 1, 1, 1], true, DEFAULT),
    (&[3, 4, 5, 6], &[4, 4, 5, 6], true, DEFAULT),
    (
        &[1, 4, 5, 6],
        &[4, 4, 3, 3],
        true,
        options([1, 1], ConvPadding::Same, [1, 1], 1),
    ),
    (&[1, 300, 3, 2], &[2, 300, 3, 2], false, DEFAULT),
    (
        &[1, 2, 5, 6],
        &[1, 2, 3, 3],
        true,
        options([3, 2], ConvPadding::Zeros([2, 1]), [2, 1], 1),
    ),
];

fn form_problem(&(input, weight, has_bias, options): &Form, seed: u32) -> Problem {
    Problem {
        input: (input.to_vec(), finite(count(input), seed)),
        weight: (weight.to_vec(), finite(count(weight), seed + 1)),
        bias: has_bias.then(|| finite(weight[0], seed + 2)),
        options,
    }
}
