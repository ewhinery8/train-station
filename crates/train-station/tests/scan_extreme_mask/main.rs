//! `cumsum`, `cumprod`, `max`, `min`, `argmax`, `argmin`, `all` and `any` on F32 against a committed
//! LibTorch 2.14 probe (tables in `table.rs`) and definitions written here:
//! IEEE and double-accumulated scans, axes, ranks, empty extents, views, signed and nonfinite seeds,
//! refusals and the tie-split gradient routing of `max`/`min`.
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, ReduceOptions, Runtime, Tensor, TensorError,
};

mod extreme;
mod mask;
mod runtime_mask;
mod scan;
mod scan_lanes;
mod table;

pub(crate) const INF: f32 = f32::INFINITY;
pub(crate) const NAN: f32 = f32::NAN;

/// One runtime per worker budget, so the scans and reductions run serially and in parallel.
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

pub(crate) fn float_tensor(values: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_iter(values.iter().copied(), shape).unwrap()
}

pub(crate) fn leaf(values: &[f32], shape: &[usize]) -> Tensor {
    float_tensor(values, shape).requires_grad(true).unwrap()
}

pub(crate) fn options(dims: &[isize], keepdim: bool) -> ReduceOptions {
    ReduceOptions::new(dims.to_vec(), keepdim)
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

/// The LibTorch result recorded under `name`.
pub(crate) fn probe(name: &str) -> &'static [u32] {
    table::PROBE
        .iter()
        .find(|(recorded, _)| *recorded == name)
        .unwrap_or_else(|| panic!("no probe row {name}"))
        .1
}

/// Bit equality with the recorded row, except that two NaNs agree whatever their payload.
pub(crate) fn assert_probe(name: &str, actual: &[f32]) {
    let expected = probe(name);
    assert_eq!(actual.len(), expected.len(), "{name}: length");

    for (index, (&got, &bits)) in actual.iter().zip(expected).enumerate() {
        let want = f32::from_bits(bits);
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == bits,
            "{name}[{index}]: got {:#010x}, ATen {bits:#010x}",
            got.to_bits()
        );
    }
}

pub(crate) fn assert_tensor_probe(name: &str, tensor: &Tensor) {
    assert_probe(name, &tensor.to_vec::<f32>().unwrap());
}

/// The probe's `[2, 3]` matrix `1..=6`.
pub(crate) fn matrix() -> Tensor {
    float_tensor(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
}
