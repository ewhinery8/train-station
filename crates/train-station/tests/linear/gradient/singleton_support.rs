use train_station::{
    BuiltinCpuProvider, CpuExecutionOptions, CpuFeatures, IsaLane, Runtime, SliceRange, Tensor,
};

use super::{backward, float_tensor};

pub(super) fn singleton_runtimes() -> Vec<(Runtime, IsaLane, u32)> {
    let host = CpuFeatures::detect();
    let mut tiers = vec![(CpuFeatures::NONE, IsaLane::Scalar)];
    if host.sse2() {
        tiers.push((CpuFeatures::NONE.with_sse2(true), IsaLane::Sse));
    }
    if host.avx2() && host.fma() {
        tiers.push((
            CpuFeatures::NONE.with_avx2(true).with_fma(true),
            IsaLane::Avx2,
        ));
    }
    if host.avx512f() && host.fma() {
        tiers.push((
            CpuFeatures::NONE.with_avx512f(true).with_fma(true),
            IsaLane::Avx512,
        ));
    }

    let mut runtimes = Vec::new();
    for (features, isa) in tiers {
        for workers in [1, 4] {
            let runtime = Runtime::builder()
                .fusion(false)
                .cpu_features(features)
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .dispatch_trace_limit(32)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();
            // A three-core host (a macOS ARM64 runner) grants no team of four.
            let granted = runtime
                .cpu_executor()
                .client_worker_limit(runtime.cpu_client());
            if cfg!(feature = "parallel") && workers as usize > granted {
                continue;
            }
            runtimes.push((runtime, isa, workers));
        }
    }

    runtimes
}

// Both NaN signs and quiet/signaling payloads, signed zeros and subnormals,
// finite rounding, underflow (with ±0.5), overflow and invalid 0 * Inf.
pub(super) const PRODUCT_BITS: [u32; 17] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x3f00_0000,
    0xbf00_0000,
    0x3f80_0001,
    0xbf80_0001,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc1_2345,
    0xffc2_3456,
    0x7f81_2345,
    0xff82_3456,
    0x0080_0000,
];

fn singleton_input(values: &[f32], layout: usize) -> Tensor {
    let width = values.len();
    match layout {
        0 => float_tensor(values, &[width]),
        1 => {
            let stored: Vec<_> = std::iter::once(99.0)
                .chain(values.iter().copied())
                .collect();
            float_tensor(&stored, &[width + 1])
                .slice(0, SliceRange::new(1, width + 1))
                .unwrap()
        }
        2 => {
            let stored: Vec<_> = values.iter().flat_map(|&value| [99.0, value]).collect();
            float_tensor(&stored, &[width, 2])
                .slice(1, SliceRange::new(1, 2))
                .unwrap()
                .squeeze(Some(1))
                .unwrap()
        }
        _ => float_tensor(&values[..1], &[1]).expand(&[width]).unwrap(),
    }
}

/// One singleton projection form, storage layout and gradient demand.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct SingletonCase {
    pub(super) prefix: usize,
    pub(super) layout: usize,
    pub(super) vector_weight: bool,
    pub(super) all_inputs: bool,
}

impl SingletonCase {
    pub(super) fn check(self, (runtime, isa): (&Runtime, IsaLane), seed_bits: u32) {
        let Self {
            prefix,
            layout,
            vector_weight,
            all_inputs,
        } = self;
        let seed = f32::from_bits(seed_bits);

        let logical: Vec<_> = PRODUCT_BITS
            .iter()
            .map(|&bits| f32::from_bits(if layout == 3 { seed_bits } else { bits }))
            .collect();

        let mut input = singleton_input(&logical, layout);
        for _ in 0..prefix {
            input = input.unsqueeze(0).unwrap();
        }
        let input = input.requires_grad(all_inputs).unwrap();

        let weight_shape = if vector_weight {
            vec![logical.len()]
        } else {
            vec![PRODUCT_BITS.len(), logical.len()]
        };

        let weight = float_tensor(&vec![1.0; weight_shape.iter().product()], &weight_shape)
            .requires_grad(true)
            .unwrap();
        let bias = float_tensor(&[0.0], &[]).requires_grad(all_inputs).unwrap();

        // A fused bias requires a matrix weight; vector forms request both operands.
        let output = input
            .linear(&weight, (!vector_weight).then_some(&bias))
            .unwrap();

        let seeds = if vector_weight {
            vec![seed]
        } else {
            PRODUCT_BITS.map(f32::from_bits).to_vec()
        };

        runtime.clear_selected_paths();
        backward(&output, &seeds, output.shape());

        let expected: Vec<_> = seeds
            .iter()
            .flat_map(|&seed| {
                logical.iter().map(move |&value| {
                    let product = (f64::from(value) * f64::from(seed)) as f32;
                    if product.is_nan() {
                        0xffc0_0000
                    } else {
                        product.to_bits()
                    }
                })
            })
            .collect();

        let gradient = weight.grad().unwrap();
        assert_eq!(gradient.shape(), weight_shape);
        assert_eq!(
            crate::bits(&gradient),
            expected,
            "{isa:?} prefix={prefix} layout={layout} vector={vector_weight} all={all_inputs} seed={seed_bits:#x}"
        );
        assert_eq!(input.grad().is_some(), all_inputs);
        assert_eq!(bias.grad().is_some(), all_inputs && !vector_weight);
        let expected_isa = if layout == 2 { IsaLane::Scalar } else { isa };

        assert!(
            runtime
                .selected_paths()
                .iter()
                .any(|path| { path.name == "adjoint_pointwise_cpu" && path.isa() == expected_isa }),
            "pointwise {expected_isa:?} was not selected"
        );
    }
}
