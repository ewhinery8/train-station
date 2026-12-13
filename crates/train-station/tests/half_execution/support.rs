use train_station::runtime::CpuFeatures;
use train_station::{Bf16, F16, Tensor};

pub(crate) fn half(values: &[f32], shape: &[usize], brain: bool) -> Tensor {
    if brain {
        Tensor::from_iter(values.iter().copied().map(Bf16::from_f32), shape).unwrap()
    } else {
        Tensor::from_iter(values.iter().copied().map(F16::from_f32), shape).unwrap()
    }
}

pub(crate) fn bits(tensor: &Tensor, brain: bool) -> Vec<u16> {
    if brain {
        tensor
            .to_vec::<Bf16>()
            .unwrap()
            .iter()
            .map(|value| value.0)
            .collect()
    } else {
        tensor
            .to_vec::<F16>()
            .unwrap()
            .iter()
            .map(|value| value.0)
            .collect()
    }
}

pub(crate) fn tiers() -> Vec<&'static str> {
    let features = CpuFeatures::detect();
    let mut result = vec!["scalar"];
    if features.sse2() {
        result.push("sse");
    }
    if features.avx2() && features.fma() {
        result.push("avx2");
    }
    if features.avx512f() && features.fma() {
        result.push("avx512");
    }
    result
}
