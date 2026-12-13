//! `cross_entropy` / `cross_entropy_with` F32 logits and I64 class-index contract on the public
//! API, with the shared definition and runtimes: forward values are in `forward`, operand
//! storage and lifetimes in `layout`, refusals in `refusal` and gradients in `gradient`.
//!
//! The expected values are written from the definition the kernels document, with independent F64
//! arithmetic: `logp = x - max - ln(sum(exp(x - max)))`, the unsmoothed row loss `-logp[target]`
//! and the smoothed one `(1 - s) * -logp[target] + s / C * -sum(logp)`, ignored rows contribute
//! zero, `Mean` divides by the count of non-ignored rows (`0 / 0` is NaN) and a row whose maximum
//! is not finite is NaN (not a LibTorch claim; the validation family judges the reference).
//! Gradients are the log-softmax VJP of the loss contributions, `c - p * sum(c)`. Finite results
//! are compared within a few F32 ulps of the term magnitudes because the kernels sum in a fixed
//! tree; nonfinite results are compared by class, and bit equality across the automatic choice,
//! the forced kernel and worker budgets is asserted separately.
mod forward;
mod gradient;
mod half_probability;
mod layout;
mod refusal;
mod shape_classes;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{BuiltinCpuProvider, CrossEntropyOptions, LossReduction, Runtime, Tensor};

/// The one forward kernel and its version.
const KERNEL: &str = "cross_entropy_cpu_scalar";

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

/// One runtime per dispatch (the automatic choice, then the forced kernel) and worker count.
fn runtimes() -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    let mut runtimes = Vec::new();

    for dispatch in [
        DispatchMode::automatic(),
        DispatchMode::force(KERNEL, "1.0.0"),
    ] {
        for workers in [1, 4] {
            runtimes.push(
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
            );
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

fn index_tensor(values: &[i64], shape: &[usize]) -> Tensor {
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

/// One expected element: the value written from the definition and the magnitude it is judged by.
#[derive(Clone, Copy)]
struct Expected {
    value: f32,
    scale: f64,
}

/// Equal within a few ulps of the term magnitudes for finite results, and the same class (NaN or
/// the same infinity) otherwise; the floor admits subnormal flushing.
fn agrees(got: f32, want: Expected) -> bool {
    if want.value.is_nan() {
        return got.is_nan();
    }
    if want.value.is_infinite() {
        return got == want.value;
    }

    let tolerance = 16.0 * f64::from(f32::EPSILON) * want.scale + 1e-37;
    (f64::from(got) - f64::from(want.value)).abs() <= tolerance
}

/// The row geometry of logits `shape`: classes, spatial extent and the number of target rows.
fn geometry(shape: &[usize]) -> (usize, usize, usize) {
    if shape.len() == 1 {
        return (shape[0], 1, 1);
    }

    let classes = shape[1];
    let spatial: usize = shape[2..].iter().product();
    let rows = shape[0] * spatial;
    (classes, if rows == 0 { 1 } else { spatial }, rows)
}

/// One cross entropy call over logical row-major values.
#[derive(Clone)]
struct Call {
    logits: (Vec<usize>, Vec<f32>),
    target: (Vec<usize>, Vec<i64>),
    options: CrossEntropyOptions,
    /// Whether the default method (all-default options) makes the call.
    default: bool,
}

impl Call {
    /// A call over deterministic finite logits with targets cycling through the classes;
    /// every `ignored`-th target (when nonzero) is the default ignored index.
    fn form((logits, ignored): (&[usize], usize), options: CrossEntropyOptions, seed: u32) -> Self {
        let (classes, _, rows) = geometry(logits);
        let target_shape = if logits.len() == 1 {
            Vec::new()
        } else {
            [&logits[..1], &logits[2..]].concat()
        };

        Self {
            logits: (
                logits.to_vec(),
                finite(logits.iter().product(), seed.wrapping_add(1)),
            ),
            target: (
                target_shape,
                (0..rows)
                    .map(|row| {
                        if ignored != 0 && row % ignored == ignored - 1 {
                            -100
                        } else {
                            ((row * 3 + seed as usize) % classes.max(1)) as i64
                        }
                    })
                    .collect(),
            ),
            options,
            default: false,
        }
    }

    fn run(&self) -> Tensor {
        let logits = float_tensor(&self.logits.1, &self.logits.0);
        let target = index_tensor(&self.target.1, &self.target.0);

        if self.default {
            logits.cross_entropy(&target)
        } else {
            logits.cross_entropy_with(&target, self.options)
        }
        .unwrap()
    }

    fn row_values(&self, row: usize) -> Vec<f64> {
        let (classes, spatial, _) = geometry(&self.logits.0);
        let (batch, position) = (row / spatial, row % spatial);
        (0..classes)
            .map(|class| f64::from(self.logits.1[(batch * classes + class) * spatial + position]))
            .collect()
    }

    fn ignored(&self, row: usize) -> bool {
        self.target.1[row] == self.options.ignore_index()
    }

    fn valid(&self) -> usize {
        (0..self.target.1.len())
            .filter(|&row| !self.ignored(row))
            .count()
    }

    /// `(alpha, beta, smoothed)`: the target and uniform weights of the smoothed loss.
    fn weights(&self) -> (f64, f64, bool) {
        let smoothing = self.options.label_smoothing();
        let classes = geometry(&self.logits.0).0 as f64;
        if smoothing > 0.0 {
            (1.0 - smoothing, smoothing / classes, true)
        } else {
            (1.0, 0.0, false)
        }
    }

    /// The row statistics `(max, shift)` of one row, `None` when the maximum is not finite.
    fn normalizer(&self, row: usize) -> Option<(f64, f64)> {
        let values = self.row_values(row);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        if values.iter().any(|value| value.is_nan()) || !max.is_finite() {
            return None;
        }

        let sum: f64 = values.iter().map(|value| (value - max).exp()).sum();
        Some((max, sum.ln()))
    }

    /// The loss of one non-ignored row and its magnitude.
    fn row_loss(&self, row: usize) -> Expected {
        let Some((max, shift)) = self.normalizer(row) else {
            return Expected {
                value: f32::NAN,
                scale: 0.0,
            };
        };

        let values = self.row_values(row);
        let (alpha, beta, smoothed) = self.weights();
        let target = self.target.1[row] as usize;
        let logp = |class: usize| values[class] - max - shift;
        // The log-sum-exp rounds its sum at about one ulp of one, so one is part of every term.
        let magnitude = |class: usize| (values[class] - max).abs() + shift.abs() + 1.0;
        let nll = -logp(target);

        if !smoothed {
            return Expected {
                value: nll as f32,
                scale: magnitude(target),
            };
        }

        let smooth: f64 = (0..values.len()).map(|class| -logp(class)).sum();
        let scale =
            alpha * magnitude(target) + beta * (0..values.len()).map(magnitude).sum::<f64>();
        // The uniform sum accumulates in F32, so a sum beyond the F32 range is infinite.
        let smooth = f64::from(smooth as f32);

        Expected {
            value: (alpha * nll + beta * smooth) as f32,
            scale,
        }
    }

    fn expected(&self) -> Vec<Expected> {
        let mut expected = self.reduced();

        // With no classes the uniform weight `s / 0` is infinite, and it multiplies the zero
        // uniform sum of every row (ignored rows included) and of an empty reduction.
        if geometry(&self.logits.0).0 == 0 && self.weights().2 {
            for element in &mut expected {
                element.value = f32::NAN;
            }
        }

        expected
    }

    fn reduced(&self) -> Vec<Expected> {
        let rows = self.target.1.len();

        let losses: Vec<Expected> = (0..rows)
            .map(|row| {
                if self.ignored(row) {
                    Expected {
                        value: 0.0,
                        scale: 0.0,
                    }
                } else {
                    self.row_loss(row)
                }
            })
            .collect();

        if self.options.reduction() == LossReduction::None {
            return losses;
        }

        let total: f64 = losses.iter().map(|loss| f64::from(loss.value)).sum();
        let scale: f64 = losses.iter().map(|loss| loss.scale).sum();

        if self.options.reduction() == LossReduction::Sum {
            return vec![Expected {
                value: total as f32,
                scale,
            }];
        }

        let valid = self.valid() as f64;
        vec![Expected {
            value: (total / valid) as f32,
            scale: scale / valid,
        }]
    }

    fn output_shape(&self) -> Vec<usize> {
        if self.options.reduction() == LossReduction::None {
            self.target.0.clone()
        } else {
            Vec::new()
        }
    }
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
    assert_outputs(label, &call.run(), (&call.output_shape(), &call.expected()));
}

fn options(reduction: LossReduction, ignore_index: i64, smoothing: f64) -> CrossEntropyOptions {
    CrossEntropyOptions::new()
        .with_reduction(reduction)
        .with_ignore_index(ignore_index)
        .with_label_smoothing(smoothing)
}

const REDUCTIONS: [LossReduction; 3] =
    [LossReduction::None, LossReduction::Mean, LossReduction::Sum];

/// Logits shape and the period of ignored targets (zero for none).
type Form = (&'static [usize], usize);

const FORMS: [Form; 27] = [
    (&[1], 0),
    (&[7], 0),
    (&[1024], 0),
    (&[1, 1], 0),
    (&[3, 1], 0),
    (&[1, 5], 0),
    (&[3, 7], 0),
    (&[3, 7], 2),
    (&[6, 7], 1),
    (&[4, 8], 0),
    (&[5, 16], 3),
    (&[2, 17], 0),
    (&[2, 33], 2),
    (&[3, 511], 0),
    (&[3, 512], 2),
    (&[3, 513], 0),
    (&[2, 1023], 0),
    (&[2, 1024], 2),
    (&[2, 1025], 0),
    (&[3, 4097], 2),
    (&[2, 7, 3], 0),
    (&[2, 7, 3], 4),
    (&[2, 3, 2, 2], 3),
    (&[1, 5, 1], 0),
    (&[3, 1, 4], 0),
    (&[2, 2, 1, 3, 1, 2, 2, 1, 3], 0),
    (&[4, 9, 1, 1], 2),
];

/// Forms with no rows or no classes, which only ignored targets can address.
const EMPTY_FORMS: [&[usize]; 7] = [
    &[0, 7],
    &[0, 3, 4],
    &[2, 7, 0],
    &[0, 0],
    &[2, 0],
    &[2, 0, 3],
    &[3, 0, 0],
];
