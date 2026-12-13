//! `layer_norm` / `layer_norm_eps` F32 contract on the public API, with the shared definition and
//! runtimes: forward values are in `forward`, operand storage and lifetimes in `layout`, refusals
//! in `refusal` and gradients in `gradient`.
//!
//! The expected values are written from the definition the kernels document, with independent
//! statistics: a two-pass F64 mean and variance, `rstd = 1 / sqrt(variance + epsilon)`, the
//! normalized unit rounded to F32, then a separately rounded affine multiply and add (not a
//! LibTorch claim; the validation family judges the reference). Finite results are compared within
//! a few F32 ulps of the term magnitudes because the kernels sum in a fixed tree; nonfinite
//! results are compared by class, and bit equality across kernels and worker budgets is asserted
//! separately.
mod forward;
mod gradient;
mod layout;
mod refusal;
mod shape_classes;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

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

/// Kernel names with the host feature each needs, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["layer_norm_cpu_scalar"];

    for (name, available) in [
        ("layer_norm_cpu_sse", host.sse2()),
        ("layer_norm_cpu_avx2", host.avx2()),
        ("layer_norm_cpu_avx512", host.avx512f()),
    ] {
        if available {
            kernels.push(name);
        }
    }

    kernels
}

/// One runtime per forced kernel and worker count, plus the automatic choice, automatic first.
fn runtimes() -> Vec<Runtime> {
    runtimes_by_kernel()
        .into_iter()
        .map(|(_, runtime)| runtime)
        .collect()
}

/// The runtimes with the forced kernel's name, `None` for the automatic choice.
fn runtimes_by_kernel() -> Vec<(Option<&'static str>, Runtime)> {
    let host = CpuFeatures::detect();
    let mut dispatches = vec![(None, DispatchMode::automatic())];

    dispatches.extend(
        forced_kernels(host)
            .into_iter()
            .map(|name| (Some(name), DispatchMode::force(name, "1.0.0"))),
    );

    let mut runtimes = Vec::new();
    for (name, dispatch) in dispatches {
        for workers in [1, 4] {
            runtimes.push((
                name,
                Runtime::builder()
                    .fusion(false)
                    .cpu_features(host)
                    .dispatch_mode(dispatch.clone())
                    .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                    .dispatch_trace_limit(64)
                    .install(BuiltinCpuProvider)
                    .unwrap()
                    .build()
                    .unwrap(),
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

/// Deterministic finite values in `[-2, 2)` with full mantissas, so rounding differences show.
fn finite(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 8) as f32 / (1 << 23) as f32) * 4.0 - 2.0
        })
        .collect()
}

/// Signed dyadic values (multiples of 1/4 in [-2, 2)), so every sum is exact in any order.
fn dyadic(count: usize, seed: u32) -> Vec<f32> {
    (0..count)
        .map(|index| (((index as u32 * 7 + seed * 5) % 16) as f32 - 8.0) * 0.25)
        .collect()
}

/// The F64 row statistics of one row: `(mean, rstd)` from independent two-pass sums.
fn statistics(row: &[f32], epsilon: f64) -> (f64, f64) {
    let count = row.len() as f64;
    let mean = row.iter().map(|&value| f64::from(value)).sum::<f64>() / count;
    let variance = row
        .iter()
        .map(|&value| (f64::from(value) - mean) * (f64::from(value) - mean))
        .sum::<f64>()
        / count;

    (mean, 1.0 / (variance + epsilon).sqrt())
}

/// One expected element: the value written from the definition and the magnitude it is judged by.
#[derive(Clone, Copy)]
struct Expected {
    value: f32,
    scale: f64,
}

/// One layer norm call: logical row-major values; `shape` is the normalized trailing shape and
/// the affine operands have exactly that shape. `epsilon` is `None` for the default method.
#[derive(Clone)]
struct Call {
    input: (Vec<usize>, Vec<f32>),
    shape: Vec<usize>,
    weight: Option<Vec<f32>>,
    bias: Option<Vec<f32>>,
    epsilon: Option<f64>,
}

impl Call {
    /// The call that the 1e-5 default method makes, over deterministic finite values.
    fn form(&(input, shape, affine): &Form, seed: u32) -> Self {
        let count = |dims: &[usize]| dims.iter().product::<usize>();
        Self {
            input: (input.to_vec(), finite(count(input), seed)),
            shape: shape.to_vec(),
            weight: (affine & 1 != 0).then(|| finite(count(shape), seed + 1)),
            bias: (affine & 2 != 0).then(|| finite(count(shape), seed + 2)),
            epsilon: None,
        }
    }

    fn extent(&self) -> usize {
        self.shape.iter().product()
    }

    fn run(&self) -> Tensor {
        let input = float_tensor(&self.input.1, &self.input.0);
        let weight = self
            .weight
            .as_ref()
            .map(|values| float_tensor(values, &self.shape));
        let bias = self
            .bias
            .as_ref()
            .map(|values| float_tensor(values, &self.shape));

        match self.epsilon {
            None => input.layer_norm(&self.shape, weight.as_ref(), bias.as_ref()),
            Some(epsilon) => {
                input.layer_norm_eps(&self.shape, weight.as_ref(), bias.as_ref(), epsilon)
            }
        }
        .unwrap()
    }

    fn expected(&self) -> Vec<Expected> {
        let extent = self.extent();
        let epsilon = self.epsilon.unwrap_or(1e-5);
        let rows = self.input.1.len().checked_div(extent).unwrap_or(0);
        let mut expected = Vec::with_capacity(self.input.1.len());

        for row in 0..rows {
            let values = &self.input.1[row * extent..(row + 1) * extent];
            let (mean, rstd) = statistics(values, epsilon);

            for (index, &value) in values.iter().enumerate() {
                let unit = ((f64::from(value) - mean) * rstd) as f32;
                let mut result = unit;
                let mut scale = f64::from(unit).abs();

                if let Some(weight) = &self.weight {
                    result *= weight[index];
                    scale = (f64::from(unit) * f64::from(weight[index])).abs();
                }
                if let Some(bias) = &self.bias {
                    result += bias[index];
                    scale += f64::from(bias[index]).abs();
                }

                expected.push(Expected {
                    value: result,
                    scale,
                });
            }
        }

        expected
    }
}

/// Equal within a few ulps of the term magnitudes for finite results, and the same class (NaN or
/// the same infinity) otherwise; the floor admits subnormal rounding.
fn agrees(got: f32, want: Expected) -> bool {
    if want.value.is_nan() {
        return got.is_nan();
    }
    if want.value.is_infinite() {
        return got == want.value;
    }
    let tolerance = 4.0 * f64::from(f32::EPSILON) * want.scale + 4.0 * f64::from(f32::from_bits(1));

    (f64::from(got) - f64::from(want.value)).abs() <= tolerance
}

fn assert_outputs(label: &str, output: &Tensor, (shape, expected): (&[usize], &[Expected])) {
    assert_eq!(output.shape(), shape, "{label}: shape");
    let actual = output.to_vec::<f32>().unwrap();
    assert_eq!(actual.len(), expected.len(), "{label}: length");

    for (index, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            agrees(got, want),
            "{label}: element {index}: got {got:e}, expected {:e}",
            want.value
        );
    }
}

fn assert_call(label: &str, call: &Call) {
    assert_outputs(label, &call.run(), (&call.input.0, &call.expected()));
}

/// Input shape, normalized trailing shape and affine presence (bit 0 weight, bit 1 bias).
type Form = (&'static [usize], &'static [usize], u8);

const FORMS: [Form; 34] = [
    (&[1], &[1], 0),
    (&[1], &[1], 3),
    (&[3], &[3], 3),
    (&[2, 1], &[1], 3),
    (&[2, 1], &[1], 0),
    (&[3, 7], &[7], 0),
    (&[3, 7], &[7], 1),
    (&[3, 7], &[7], 2),
    (&[3, 7], &[7], 3),
    (&[4, 8], &[8], 3),
    (&[5, 16], &[16], 3),
    (&[2, 17], &[17], 3),
    (&[2, 33], &[33], 3),
    (&[2, 511], &[511], 1),
    (&[2, 512], &[512], 3),
    (&[2, 513], &[513], 3),
    (&[1, 1023], &[1023], 0),
    (&[1, 1024], &[1024], 3),
    (&[1, 1025], &[1025], 2),
    (&[8, 4097], &[4097], 3),
    (&[2, 3, 5], &[5], 3),
    (&[2, 3, 5], &[3, 5], 3),
    (&[2, 3, 5], &[2, 3, 5], 1),
    (&[2, 3, 4, 5], &[3, 4, 5], 3),
    (&[2, 3, 4, 5], &[3, 4, 5], 0),
    (&[2, 2, 1, 3, 1, 2, 2, 1, 3], &[2, 1, 3], 3),
    (&[0, 7], &[7], 3),
    (&[0, 7], &[7], 0),
    (&[3, 0], &[0], 3),
    (&[3, 0], &[0], 0),
    (&[2, 0, 4], &[0, 4], 0),
    (&[2, 0, 4], &[4], 3),
    (&[0, 0], &[0], 0),
    (&[2, 3, 0], &[3, 0], 3),
];
