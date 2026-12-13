//! `norm`, `logsumexp`, `softmax` and `log_softmax` on F32 against a committed LibTorch 2.14 probe
//! (tables in `table.rs`): nonfinite and large-magnitude rows, axes, keepdim,
//! empty extents, views and seeded gradients, with each difference from ATen pinned where it is
//! retained.
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, NormOptions, Runtime, Tensor, TensorError,
};

mod logsumexp;
mod norm;
mod softmax;
mod table;

pub(crate) const INF: f32 = f32::INFINITY;
pub(crate) const NAN: f32 = f32::NAN;

/// One runtime per worker budget, so the rows run serially and in parallel.
pub(crate) fn runtimes() -> Vec<Runtime> {
    [1, 4]
        .into_iter()
        .map(|workers| {
            Runtime::builder()
                .fusion(false)
                .cpu_features(CpuFeatures::detect())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap()
        })
        .collect()
}

/// The probe's one-dimensional rows, shared by the four operations.
pub(crate) fn rows() -> Vec<(&'static str, Vec<f32>)> {
    let ramp: Vec<f32> = (0..37).map(|i| 0.37f32 * i as f32 - 6.0).collect();

    vec![
        ("mix", vec![3.0, -4.0, 0.0, 1.5]),
        ("zeros", vec![0.0, 0.0, 0.0]),
        ("nan", vec![1.0, NAN, 2.0]),
        ("inf", vec![1.0, INF, 2.0]),
        ("ninf", vec![1.0, -INF, 2.0]),
        ("infnan", vec![INF, NAN]),
        ("allinf", vec![INF, INF]),
        ("allninf", vec![-INF, -INF]),
        ("ninf0", vec![-INF, 0.0]),
        ("big", vec![1e30, 1e30]),
        ("tiny", vec![1e-30, 1e-30]),
        ("negz", vec![-0.0, -0.0]),
        ("sub", vec![1e-40, 1e-40]),
        ("single", vec![5.0]),
        ("hi", vec![88.0, 89.0, 90.0]),
        ("lo", vec![-1e30, -1e30]),
        ("huge", vec![3e38, 3e38]),
        ("gap", vec![0.0, -30.0]),
        ("deep", vec![-1000.0, -1000.0]),
        ("ramp", ramp),
        ("infninf", vec![INF, -INF]),
        ("ninfnan", vec![-INF, NAN]),
        ("mixed", vec![1e30, 1.0, -5.0]),
    ]
}

/// Four-lane rows for the seeded gradients.
pub(crate) fn gradient_rows() -> Vec<(&'static str, [f32; 4])> {
    vec![
        ("mix", [3.0, -4.0, 0.0, 1.5]),
        ("big", [1e30, 1e30, 1.0, 2.0]),
        ("inf", [1.0, INF, 2.0, 3.0]),
        ("ninf", [1.0, -INF, 2.0, 3.0]),
        ("allinf", [INF; 4]),
        ("allninf", [-INF; 4]),
        ("nan", [1.0, NAN, 2.0, 3.0]),
        ("hi", [88.0, 89.0, 90.0, 91.0]),
        ("zeros", [0.0; 4]),
        ("deep", [-1000.0; 4]),
        ("ninfone", [-INF, -INF, -INF, 0.0]),
    ]
}

pub(crate) const SEEDS: [(&str, [f32; 4]); 5] = [
    ("signed", [1.5, -2.0, 0.5, 4.0]),
    ("inf", [INF, 1.0, 1.0, 1.0]),
    ("nan", [1.0, NAN, 1.0, 1.0]),
    ("negzero", [-0.0, -0.0, -0.0, -0.0]),
    ("cancel", [1e8, 1.0, -1e8, 0.0]),
];

pub(crate) fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

pub(crate) fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
}

pub(crate) fn matrix() -> Tensor {
    float_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
}

pub(crate) fn backward(output: &Tensor, seed: &[f32]) {
    output
        .backward_with(
            BackwardOptions::new()
                .with_seed(float_tensor(seed, output.shape()))
                .with_retain(false),
        )
        .unwrap();
}

pub(crate) fn refusal(result: Result<Tensor, TensorError>) -> ErrorKind {
    match result {
        Err(error) => error.kind(),
        Ok(_) => panic!("the call must be refused"),
    }
}

pub(crate) fn p_options(power: f32, dims: Option<&[isize]>, keepdim: bool) -> NormOptions {
    NormOptions::new(
        power,
        dims.map(|dims| dims.to_vec().into_boxed_slice()),
        keepdim,
    )
}

/// The LibTorch result recorded under `name`.
pub(crate) fn probe(name: &str) -> &'static [u32] {
    table::PROBE
        .iter()
        .find(|(recorded, _)| *recorded == name)
        .unwrap_or_else(|| panic!("no probe row {name}"))
        .1
}

/// ULP distance between two finite values of the same sign class.
fn ulps(left: f32, right: f32) -> u64 {
    let ordered = |value: f32| {
        let bits = value.to_bits() as i64;
        if bits >= 0x8000_0000 {
            0x8000_0000 - bits
        } else {
            bits
        }
    };

    ordered(left).abs_diff(ordered(right))
}

/// ATen's value: NaNs agree whatever their payload, infinities and zeros agree bit for bit and
/// finite values agree within `tolerance` ULP (the canonical order and exponential differ).
pub(crate) fn assert_close(name: &str, actual: &[f32], tolerance: u64) {
    compare(name, actual, |got, want| ulps(got, want) <= tolerance);
}

/// As [`assert_close`] for results that subtract nearly equal terms (`x - lse`, `y * (g - dot)`):
/// the rounding of the intermediate is `scale` ULP of the larger of `8` and the value, so the
/// finite bound is `units` of those.
pub(crate) fn assert_scaled(name: &str, actual: &[f32], units: u64) {
    compare(name, actual, |got, want| {
        let unit = f32::EPSILON * want.abs().max(8.0);
        (got - want).abs() <= units as f32 * unit
    });
}

pub(crate) fn compare(name: &str, actual: &[f32], finite: impl Fn(f32, f32) -> bool) {
    let expected = probe(name);
    assert_eq!(actual.len(), expected.len(), "{name}: length");

    for (index, (&got, &bits)) in actual.iter().zip(expected).enumerate() {
        let want = f32::from_bits(bits);
        let agree = if want.is_nan() || got.is_nan() {
            want.is_nan() && got.is_nan()
        } else if want.is_infinite() || want == 0.0 || got == 0.0 {
            got.to_bits() == bits
        } else {
            finite(got, want)
        };
        assert!(
            agree,
            "{name}[{index}]: got {:#010x} ({got:e}), ATen {bits:#010x} ({want:e})",
            got.to_bits()
        );
    }
}

pub(crate) fn assert_tensor(name: &str, tensor: &Tensor, tolerance: u64) {
    assert_close(name, &tensor.to_vec::<f32>().unwrap(), tolerance);
}

pub(crate) fn assert_tensor_scaled(name: &str, tensor: &Tensor, units: u64) {
    assert_scaled(name, &tensor.to_vec::<f32>().unwrap(), units);
}

pub(crate) fn gradient(tensor: &Tensor) -> Vec<f32> {
    tensor.grad().unwrap().to_vec::<f32>().unwrap()
}

mod shape_classes;
mod typed_shapes;
