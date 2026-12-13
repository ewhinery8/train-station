//! `scaled_dot_product_attention` / `scaled_dot_product_attention_with` F32 query/key/value and
//! Bool or F32 mask contract on the public API, with the shared definition and runtimes:
//! forward values are in `forward`, operand storage and lifetimes in `layout`, refusals in
//! `refusal` and gradients in `gradient`; the expected-value definition of a call is in
//! `definition`.
//!
//! The expected values are written from the definition the kernels document, with independent F64
//! arithmetic: the query is scaled by the scale as one F32 factor and the key is read as is,
//! a score is `dot(q, k) + mask` (a false Bool mask element is `-Inf`; causal
//! masks `key > query`), a row whose scores contain a NaN or whose maximum is `+Inf` is NaN, a row
//! whose scores are all `-Inf` has zero weights, and the output is `sum(p * v)` with IEEE
//! products (a zero weight times a nonfinite value is NaN). Gradients are the softmax VJP
//! `ds = p * (dp - delta)` with `dp = seed . v` and `delta = sum(p * dp)`; the float mask receives
//! `ds` (reduced over the broadcast axes). Finite results are compared within a few F32 ulps of
//! the term magnitudes because the kernels sum in packed tiles; nonfinite results are compared by
//! class, and bit equality across worker budgets and the automatic choice is asserted separately.
mod definition;
mod forward;
mod gradient;
mod layout;
mod refusal;
mod shape_classes;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{AttentionOptions, Bool, BuiltinCpuProvider, Runtime, Tensor};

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

/// Kernel names the host can run, scalar first.
fn forced_kernels(host: CpuFeatures) -> Vec<&'static str> {
    let mut kernels = vec!["attention_cpu_scalar"];
    for (name, available) in [
        ("attention_cpu_avx2", host.avx2() && host.fma()),
        ("attention_cpu_avx512", host.avx512f() && host.fma()),
    ] {
        if available {
            kernels.push(name);
        }
    }

    kernels
}

/// The runtimes with the forced kernel's name, `None` for the automatic choice, each kernel at
/// worker budgets 1 then 4 (so consecutive pairs differ only in the worker budget).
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

fn runtimes() -> Vec<Runtime> {
    runtimes_by_kernel()
        .into_iter()
        .map(|(_, runtime)| runtime)
        .collect()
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

/// One expected element: the value written from the definition and the magnitude it is judged by.
#[derive(Clone, Copy)]
struct Expected {
    value: f32,
    scale: f64,
}

/// Equal within a few ulps of the term magnitudes for finite results, and the same class (NaN or
/// the same infinity) otherwise. The floor admits subnormal flushing; a finite expectation near
/// the F32 range admits the same-signed infinity because the kernels accumulate in F32.
fn agrees(got: f32, want: Expected) -> bool {
    if want.value.is_nan() {
        return got.is_nan();
    }
    if want.value.is_infinite() {
        return got == want.value;
    }
    if want.value.abs() >= 1e38 && got.is_infinite() {
        return got.is_sign_positive() == want.value.is_sign_positive();
    }

    let tolerance = 64.0 * f64::from(f32::EPSILON) * want.scale + 1e-30;
    (f64::from(got) - f64::from(want.value)).abs() <= tolerance
}

fn assert_values(label: &str, got: &[f32], want: &[Expected]) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (index, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(
            agrees(got, want),
            "{label}: element {index}: got {got:e}, expected {:e} (scale {:e})",
            want.value,
            want.scale
        );
    }
}

/// The values of one mask operand.
#[derive(Clone)]
enum MaskValues {
    Bool(Vec<bool>),
    Float(Vec<f32>),
}

/// One logical F32 operand: its shape and row-major values.
#[derive(Clone)]
struct Operand {
    shape: Vec<usize>,
    values: Vec<f32>,
}

impl Operand {
    fn new(shape: &[usize], seed: u32) -> Self {
        Self {
            shape: shape.to_vec(),
            values: finite(shape.iter().product(), seed),
        }
    }

    fn tensor(&self) -> Tensor {
        float_tensor(&self.values, &self.shape)
    }

    /// The matrix `[rows, columns]` of this operand for the broadcast `coordinates`.
    fn base(&self, coordinates: &[usize]) -> usize {
        let rank = self.shape.len();
        ravel(coordinates, &self.shape[..rank - 2]) * self.shape[rank - 2] * self.shape[rank - 1]
    }
}

/// The geometry the three operands broadcast to.
struct Geometry {
    prefix: Vec<usize>,
    queries: usize,
    keys: usize,
    depth: usize,
    values: usize,
}

/// Flat index of `coordinates` right-aligned against `shape`; extent-one axes read coordinate 0.
fn ravel(coordinates: &[usize], shape: &[usize]) -> usize {
    let lead = coordinates.len() - shape.len();
    shape.iter().enumerate().fold(0, |flat, (axis, &extent)| {
        flat * extent
            + if extent == 1 {
                0
            } else {
                coordinates[lead + axis]
            }
    })
}

fn unravel(mut flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut coordinates = vec![0; shape.len()];
    for axis in (0..shape.len()).rev() {
        coordinates[axis] = flat % shape[axis];
        flat /= shape[axis];
    }
    coordinates
}

/// One attention call over logical row-major values.
#[derive(Clone)]
struct Call {
    query: Operand,
    key: Operand,
    value: Operand,
    mask: Option<(Vec<usize>, MaskValues)>,
    options: AttentionOptions,
    /// Whether the default method (no mask, default options) makes the call.
    default: bool,
}

impl Call {
    /// A call over deterministic finite operands of these shapes, no mask, default options.
    fn form((query, key, value): (&[usize], &[usize], &[usize]), seed: u32) -> Self {
        Self {
            query: Operand::new(query, seed + 1),
            key: Operand::new(key, seed + 2),
            value: Operand::new(value, seed + 3),
            mask: None,
            options: AttentionOptions::new(),
            default: false,
        }
    }

    fn with_options(mut self, options: AttentionOptions) -> Self {
        self.options = options;
        self
    }

    fn with_bool_mask(mut self, shape: &[usize], seed: u32) -> Self {
        let count = shape.iter().product::<usize>();
        let values = (0..count)
            .map(|index| !(index as u32 * 7 + seed).is_multiple_of(5))
            .collect();
        self.mask = Some((shape.to_vec(), MaskValues::Bool(values)));
        self
    }

    fn with_float_mask(mut self, shape: &[usize], seed: u32) -> Self {
        let values = finite(shape.iter().product(), seed);
        self.mask = Some((shape.to_vec(), MaskValues::Float(values)));
        self
    }

    fn mask_tensor(&self) -> Option<Tensor> {
        self.mask.as_ref().map(|(shape, values)| match values {
            MaskValues::Bool(values) => {
                Tensor::from_iter(values.iter().map(|&value| Bool(u8::from(value))), shape).unwrap()
            }
            MaskValues::Float(values) => float_tensor(values, shape),
        })
    }

    /// The query, key, value and mask tensors.
    fn tensors(&self) -> Vec<Tensor> {
        let mut tensors = vec![self.query.tensor(), self.key.tensor(), self.value.tensor()];
        tensors.extend(self.mask_tensor());
        tensors
    }

    fn apply(&self, tensors: &[Tensor]) -> Result<Tensor, train_station::TensorError> {
        if self.default {
            tensors[0].scaled_dot_product_attention(&tensors[1], &tensors[2])
        } else {
            tensors[0].scaled_dot_product_attention_with(
                &tensors[1],
                &tensors[2],
                tensors.get(3),
                self.options,
            )
        }
    }

    fn run(&self) -> Tensor {
        self.apply(&self.tensors()).unwrap()
    }

    fn geometry(&self) -> Geometry {
        let rank = [&self.query, &self.key, &self.value]
            .iter()
            .map(|operand| operand.shape.len())
            .max()
            .unwrap();
        let mut prefix = vec![1; rank - 2];
        for operand in [&self.query, &self.key, &self.value] {
            let lead = rank - operand.shape.len();
            for (axis, &extent) in operand.shape[..operand.shape.len() - 2].iter().enumerate() {
                if extent != 1 {
                    prefix[lead + axis] = extent;
                }
            }
        }

        let (query, key, value) = (&self.query.shape, &self.key.shape, &self.value.shape);
        Geometry {
            prefix,
            queries: query[query.len() - 2],
            keys: key[key.len() - 2],
            depth: query[query.len() - 1],
            values: value[value.len() - 1],
        }
    }

    /// Whether the empty boundary (no queries or no key/value elements) handles the call.
    fn is_empty(&self) -> bool {
        let query = &self.query.shape;
        self.value.values.is_empty() || query[query.len() - 2] == 0
    }

    /// The output shape: the broadcast prefix with `[queries, values]`, except that the empty
    /// boundary keeps the query's own shape (with the value width), as the reference does.
    fn output_shape(&self) -> Vec<usize> {
        if self.is_empty() {
            let mut shape = self.query.shape.clone();
            *shape.last_mut().unwrap() = self.value.shape[self.value.shape.len() - 1];
            return shape;
        }

        let geometry = self.geometry();
        [geometry.prefix, vec![geometry.queries, geometry.values]].concat()
    }
}

/// Softmax weights of a score row over the pairs that take part; `None` is a pair that gives
/// nothing. A row with a NaN score or a `+Inf` maximum is NaN at every pair that takes part. A
/// row without a pair, or whose scores are all `-Inf`, is the empty sum: no pair gives anything.
fn weights(scores: &[Option<f64>]) -> Vec<Option<f64>> {
    let taking = || scores.iter().flatten().copied();
    let maximum = taking().fold(f64::NEG_INFINITY, f64::max);
    if taking().any(f64::is_nan) || maximum == f64::INFINITY {
        return scores.iter().map(|score| score.map(|_| f64::NAN)).collect();
    }
    if maximum == f64::NEG_INFINITY {
        return vec![None; scores.len()];
    }

    let total: f64 = taking().map(|score| (score - maximum).exp()).sum();
    scores
        .iter()
        .map(|score| score.map(|score| (score - maximum).exp() / total))
        .collect()
}

/// The largest finite score magnitude of a row (capped where the weights are saturated), the
/// factor the weights' rounding error scales the result by.
fn score_bound(scores: &[Option<f64>]) -> f64 {
    scores
        .iter()
        .flatten()
        .filter(|score| score.is_finite())
        .fold(0.0, |bound, score| f64::max(bound, score.abs()))
        .min(100.0)
}

/// A runtime with the forced kernel's name, `None` for the automatic choice.
type KernelRuntime = (Option<&'static str>, Runtime);

/// The extent forms (query, key, value): ranks 2 to 4, broadcast prefixes, key lengths around
/// the 1024-key leaf, wide depth and values, one key and zero depth.
const FORMS: [(&[usize], &[usize], &[usize]); 14] = [
    (&[1, 1], &[1, 1], &[1, 1]),
    (&[3, 5], &[7, 5], &[7, 4]),
    (&[2, 3, 5], &[1, 7, 5], &[7, 4]),
    (&[2, 2, 3, 5], &[2, 1, 7, 5], &[1, 7, 4]),
    (&[1, 1, 1, 5], &[4, 1, 7, 5], &[7, 2]),
    (&[2, 5], &[1023, 5], &[1023, 3]),
    (&[2, 5], &[1024, 5], &[1024, 3]),
    (&[2, 5], &[1025, 5], &[1025, 3]),
    (&[2, 3], &[2049, 3], &[2049, 2]),
    (&[3, 130], &[7, 130], &[7, 3]),
    (&[3, 5], &[7, 5], &[7, 130]),
    (&[3, 0], &[7, 0], &[7, 4]),
    (&[5, 3], &[1, 3], &[1, 4]),
    (&[4, 3], &[4, 3], &[4, 1]),
];

/// Forms with no queries, keys, values, depth or batch: the empty boundary and its neighbors.
const EMPTY_FORMS: [(&[usize], &[usize], &[usize]); 11] = [
    (&[0, 3], &[7, 3], &[7, 4]),
    (&[3, 5], &[0, 5], &[0, 4]),
    (&[3, 5], &[7, 5], &[7, 0]),
    (&[0, 3, 5], &[0, 7, 5], &[0, 7, 4]),
    (&[2, 0, 5], &[1, 7, 5], &[7, 4]),
    (&[3, 0], &[0, 0], &[0, 4]),
    (&[0, 0], &[0, 0], &[0, 0]),
    (&[2, 3, 5], &[2, 0, 5], &[2, 0, 4]),
    (&[3, 5], &[2, 0, 5], &[2, 0, 4]),
    (&[2, 0, 5], &[1, 7, 5], &[7, 4]),
    (&[3, 5], &[7, 5], &[2, 7, 0]),
];

/// The mask shapes that broadcast to `[prefix.., queries, keys]`: a row, a matrix, a scalar and
/// singleton forms, and the full score shape.
fn mask_shapes(call: &Call) -> Vec<Vec<usize>> {
    let geometry = call.geometry();
    let (queries, keys) = (geometry.queries, geometry.keys);
    let mut shapes = vec![vec![keys], vec![queries, keys], vec![1, 1], vec![1], vec![]];
    shapes.push(vec![queries, 1]);
    if !geometry.prefix.is_empty() {
        let ones = vec![1; geometry.prefix.len()];
        shapes.push([ones, vec![queries, keys]].concat());
        shapes.push([geometry.prefix.clone(), vec![queries, keys]].concat());
    }

    shapes
}

/// Runs `call` on every runtime: each result agrees with the definition, the two worker budgets
/// of one kernel are bit identical, and the automatic choice equals one forced kernel bit for bit.
fn assert_call(runtimes: &[KernelRuntime], label: &str, call: &Call) {
    let expected = call.expected();
    let shape = call.output_shape();
    let mut results: Vec<Vec<u32>> = Vec::new();
    for (name, runtime) in runtimes {
        let output = runtime
            .enter(|| call.apply(&call.tensors()))
            .unwrap_or_else(|error| {
                panic!("{label}: {name:?}: {error}");
            });
        assert_eq!(output.shape(), shape, "{label}: shape");
        let values = output.to_vec::<f32>().unwrap();
        assert_values(&format!("{label} {name:?}"), &values, &expected);
        results.push(values.iter().map(|value| value.to_bits()).collect());
    }

    for pair in results.chunks(2) {
        assert_eq!(pair[0], pair[1], "{label}: worker budgets 1 and 4");
    }

    assert!(
        results[2..].chunks(2).any(|pair| pair[0] == results[0]),
        "{label}: the automatic choice equals no forced kernel"
    );
}
