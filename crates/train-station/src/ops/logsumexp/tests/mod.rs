//! Dtype, shape, special-value, saved-result VJP, and canonical configuration contracts.

pub(super) mod integer_tests;

use crate::dtype::{Bf16, F16};
use crate::error::ErrorKind;
use crate::gradtrack::BackwardOptions;
use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
use crate::layout::SliceRange;
use crate::operation::Numerics;
use crate::ops::logsumexp::kernels::typed::Storage;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::tests::test_support::team_limit;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, Runtime};
use crate::tensor::Tensor;

trait Fixture: Storage {
    fn from_f64(value: f64) -> Self;
    fn as_f64(self) -> f64;
    fn bits(self) -> u64;
    const TOLERANCE: f64;
}

macro_rules! fixture {
    ($type:ty, $from:expr, $to:expr, $bits:expr, $tolerance:expr) => {
        impl Fixture for $type {
            fn from_f64(value: f64) -> Self {
                ($from)(value)
            }
            fn as_f64(self) -> f64 {
                ($to)(self)
            }
            fn bits(self) -> u64 {
                ($bits)(self)
            }
            const TOLERANCE: f64 = $tolerance;
        }
    };
}
fixture!(
    f32,
    |value: f64| value as f32,
    f64::from,
    |value: f32| u64::from(value.to_bits()),
    2e-6
);
fixture!(
    f64,
    |value: f64| value,
    |value: f64| value,
    f64::to_bits,
    2e-14
);
fixture!(
    F16,
    F16::from_f64,
    f64::from,
    |value: F16| u64::from(value.to_bits()),
    0.002
);
fixture!(
    Bf16,
    Bf16::from_f64,
    f64::from,
    |value: Bf16| u64::from(value.to_bits()),
    0.016
);

fn tensor<S: Fixture>(shape: &[usize], values: &[f64]) -> Tensor {
    let values: Vec<S> = values.iter().copied().map(S::from_f64).collect();
    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

fn close<S: Fixture>(actual: f64, expected: f64) -> bool {
    if expected.is_nan() {
        return actual.is_nan();
    }
    if expected.is_infinite() {
        return actual == expected;
    }
    (actual - expected).abs() <= S::TOLERANCE * expected.abs().max(1.0)
}

fn independent_lse(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    if !max.is_finite() {
        return max;
    }

    max + values
        .iter()
        .map(|value| (value - max).exp())
        .sum::<f64>()
        .ln()
}

fn edge_cases<S: Fixture>() {
    let input = tensor::<S>(&[2, 0, 3], &[]);
    let empty = input.logsumexp_dim(1, false).unwrap();
    assert_eq!(empty.shape(), &[2, 3]);
    assert!(
        empty
            .to_vec::<S>()
            .unwrap()
            .iter()
            .all(|value| value.as_f64() == f64::NEG_INFINITY)
    );

    let nothing = tensor::<S>(&[0, 3], &[]).logsumexp_dim(1, false).unwrap();
    assert_eq!(nothing.numel(), 0);

    for value in [-0.0, f64::from(f32::from_bits(1)), 10000.0, -10000.0] {
        let singleton = tensor::<S>(&[], &[value]).logsumexp_dim(-1, true).unwrap();
        assert_eq!(singleton.shape(), &[] as &[usize]);
        assert_eq!(
            singleton.item::<S>().unwrap().as_f64(),
            S::from_f64(value).as_f64()
        );
    }

    for (values, expected) in [
        ([f64::NEG_INFINITY, f64::NEG_INFINITY], f64::NEG_INFINITY),
        ([1.0, f64::INFINITY], f64::INFINITY),
        ([f64::NAN, 1.0], f64::NAN),
    ] {
        let input = tensor::<S>(&[2], &values).requires_grad(true).unwrap();
        let output = input.logsumexp_dim(0, false).unwrap();

        assert!(close::<S>(
            output.to_vec::<S>().unwrap()[0].as_f64(),
            expected
        ));

        output.backward().unwrap();
        let gradient = input.grad().unwrap().to_vec::<S>().unwrap();

        if expected == f64::INFINITY {
            assert_eq!(gradient[0].as_f64(), 0.0);
            assert!(gradient[1].as_f64().is_nan());
        } else {
            assert!(gradient.iter().all(|value| value.as_f64().is_nan()));
        }
    }
}

#[test]
fn new_dtypes_cover_empty_scalar_subnormal_extreme_and_nonfinite_rows() {
    edge_cases::<f64>();
    edge_cases::<F16>();
    edge_cases::<Bf16>();
}

fn multi_axis<S: Fixture>() {
    let values: Vec<f64> = (0..24).map(|index| f64::from(index) / 8.0 - 1.0).collect();
    for keepdim in [false, true] {
        let input = tensor::<S>(&[2, 3, 4], &values)
            .requires_grad(true)
            .unwrap();
        let output = input
            .logsumexp_dims(&ReduceOptions::new([-1, 0], keepdim))
            .unwrap();

        assert_eq!(
            output.shape(),
            if keepdim { &[1, 3, 1][..] } else { &[3][..] }
        );

        let published = output.to_vec::<S>().unwrap();
        let seed = tensor::<S>(&[3, 2], &[0.5, 40.0, -1.25, 40.0, 2.0, 40.0])
            .slice(1, SliceRange::new(0, 1))
            .unwrap();
        let seed = if keepdim {
            seed.unsqueeze(0).unwrap()
        } else {
            seed.squeeze(Some(1)).unwrap()
        };

        assert!(!seed.layout().is_contiguous());

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                ..BackwardOptions::default()
            })
            .unwrap();

        let gradient = input.grad().unwrap();
        assert_eq!(gradient.dtype().identity(), input.dtype().identity());
        let gradient = gradient.to_vec::<S>().unwrap();

        for (row, published) in published.iter().enumerate() {
            let mut lane = Vec::new();
            for outer in 0..2 {
                for inner in 0..4 {
                    lane.push(S::from_f64(values[outer * 12 + row * 4 + inner]).as_f64());
                }
            }

            assert!(close::<S>(published.as_f64(), independent_lse(&lane)));
            for outer in 0..2 {
                for inner in 0..4 {
                    let index = outer * 12 + row * 4 + inner;
                    let value = S::from_f64(values[index]).as_f64();
                    let expected = [0.5, -1.25, 2.0][row] * (value - published.as_f64()).exp();
                    assert!(close::<S>(gradient[index].as_f64(), expected));
                }
            }
        }
    }
}

#[test]
fn multi_axis_shapes_and_nonuniform_strided_seeds_preserve_primal_dtype() {
    multi_axis::<f64>();
    multi_axis::<F16>();
    multi_axis::<Bf16>();
}

#[test]
fn backward_consumes_published_result_at_huge_offsets() {
    fn check<S: Fixture>(offset: f64) {
        let input = tensor::<S>(&[2], &[offset, offset])
            .requires_grad(true)
            .unwrap();
        let output = input.logsumexp_dim(0, false).unwrap();

        assert_eq!(
            output.to_vec::<S>().unwrap()[0].as_f64(),
            S::from_f64(offset).as_f64()
        );

        output.backward().unwrap();
        let gradient = input.grad().unwrap().to_vec::<S>().unwrap();
        assert!(gradient.iter().all(|value| value.as_f64() == 1.0));
    }
    check::<f32>(1e8);
    check::<f64>(1e20);
    check::<F16>(10000.0);
    check::<Bf16>(10000.0);
}

#[test]
fn invalid_axes_fail_and_integral_inputs_promote_at_inference() {
    let input = tensor::<f64>(&[2, 3], &[0.0; 6]);
    assert_eq!(
        input
            .logsumexp_dims(&ReduceOptions::new([0, -2], false))
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        input.logsumexp_dim(2, false).err().unwrap().kind(),
        ErrorKind::Index
    );
    assert_eq!(
        Tensor::from_slice(&[1i32])
            .unwrap()
            .logsumexp_dim(0, false)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0]
    );

    let all = input.logsumexp_dims(&ReduceOptions::all()).unwrap();
    assert_eq!(all.shape(), &[] as &[usize]);
    assert!(close::<f64>(all.to_vec::<f64>().unwrap()[0], 6.0f64.ln()));
}

fn view_agreement<S: Fixture>() {
    let values: Vec<f64> = (0..30).map(|index| f64::from(index) / 8.0).collect();
    let parent = tensor::<S>(&[5, 6], &values);
    let view = parent
        .slice(0, SliceRange::new(1, 5))
        .unwrap()
        .slice(1, SliceRange::new(1, 6))
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    let options = ReduceOptions::new([0, 1], false);
    let strided = view
        .logsumexp_dims(&options)
        .unwrap()
        .to_vec::<S>()
        .unwrap();
    let packed = view
        .contiguous()
        .unwrap()
        .logsumexp_dims(&options)
        .unwrap()
        .to_vec::<S>()
        .unwrap();

    assert_eq!(strided[0].bits(), packed[0].bits());

    let expanded = tensor::<S>(&[1, 3], &[1.0, 2.0, 3.0])
        .expand(&[4, 3])
        .unwrap();
    let output = expanded.logsumexp_dim(0, false).unwrap();
    let result = output.to_vec::<S>().unwrap();

    for (index, value) in result.iter().enumerate() {
        assert!(close::<S>(value.as_f64(), index as f64 + 1.0 + 4.0f64.ln()));
    }
}

#[test]
fn offset_transposed_and_broadcast_inputs_match_logical_rows() {
    view_agreement::<f64>();
    view_agreement::<F16>();
    view_agreement::<Bf16>();
}

fn boundary_input<S: Fixture>(extent: usize) -> Tensor {
    let values: Vec<f64> = (0..(extent + 1) * 4)
        .map(|index| ((index * 17) % 97) as f64 / 8.0 - 5.0)
        .collect();
    tensor::<S>(&[4, extent + 1], &values)
        .slice(1, SliceRange::new(1, extent + 1))
        .unwrap()
}

fn forced<S: Fixture>(kernel: &str, workers: u32, extent: usize) -> Option<Vec<u64>> {
    let options = ReduceOptions::new([1], false);
    let input = boundary_input::<S>(extent);
    let output = input.logsumexp_dims(&options).unwrap();
    let inputs = [crate::operation::TensorSpec::new(
        S::descriptor().identity(),
        input.layout(),
        CPU_DEVICE,
    )];
    let outputs = [crate::operation::TensorSpec::new(
        S::descriptor().identity(),
        output.layout(),
        CPU_DEVICE,
    )];
    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };

    let lane = match kernel {
        "logsumexp_cpu_sse" => IsaLane::Sse,
        "logsumexp_cpu_avx2" => IsaLane::Avx2,
        _ => IsaLane::Scalar,
    };

    let configurations = super::configurations(
        &options,
        ConfigurationQuery::new(
            signature,
            None,
            if cfg!(feature = "parallel") {
                workers
            } else {
                1
            },
        ),
        lane,
    );

    assert!(
        configurations
            .as_slice()
            .iter()
            .all(|configuration| configuration.isa() == lane)
    );

    let configuration = configurations
        .as_slice()
        .iter()
        .find(|configuration| configuration.workers() == workers)?;

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .dispatch_mode(crate::kernel::DispatchMode::force_schedule(
            (kernel, "1.0.0"),
            (configuration.identity().name(), workers),
        ))
        .build()
        .unwrap();

    Some(runtime.enter(|| {
        let input = boundary_input::<S>(extent).requires_grad(true).unwrap();
        let output = input.logsumexp_dims(&options).unwrap();
        let mut bits: Vec<u64> = output
            .to_vec::<S>()
            .unwrap()
            .into_iter()
            .map(Fixture::bits)
            .collect();

        output
            .backward_with(BackwardOptions {
                seed: Some(tensor::<S>(&[4], &[0.5, -1.0, 1.5, -2.0])),
                ..BackwardOptions::default()
            })
            .unwrap();

        bits.extend(
            input
                .grad()
                .unwrap()
                .to_vec::<S>()
                .unwrap()
                .into_iter()
                .map(Fixture::bits),
        );

        bits
    }))
}

#[test]
fn scalar_sse_avx2_and_team_candidates_keep_identical_bits_at_boundaries() {
    fn check<S: Fixture>() {
        for extent in [
            0, 1, 3, 7, 15, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025, 3073, 65537,
        ] {
            let reference = forced::<S>("logsumexp_cpu_scalar", 1, extent).unwrap();
            for workers in [1, 2, 4]
                .into_iter()
                .filter(|&workers| workers <= team_limit())
            {
                for (isa, suffix) in [
                    (None, "scalar"),
                    (Some(Isa::Sse), "sse"),
                    (Some(Isa::Avx2), "avx2"),
                ] {
                    if isa.is_some_and(|isa| !isa.host_available()) {
                        continue;
                    }

                    let kernel = format!("logsumexp_cpu_{suffix}");
                    if let Some(actual) = forced::<S>(&kernel, workers, extent) {
                        assert_eq!(actual, reference, "{kernel} {extent} {workers}");
                    }
                }
            }
        }
    }
    check::<f64>();
    check::<F16>();
    check::<Bf16>();
}

#[test]
fn independent_checker_rejects_a_missing_logarithmic_sum() {
    fn check<S: Fixture>() {
        let input = tensor::<S>(&[5], &[0.0; 5]);
        let output = input.logsumexp_dim(0, false).unwrap();
        let actual = output.item::<S>().unwrap().as_f64();
        let expected = independent_lse(&[0.0; 5]);

        assert!(close::<S>(actual, expected));
        assert!(!close::<S>(0.0, expected));
    }
    check::<f64>();
    check::<F16>();
    check::<Bf16>();
}

#[test]
fn unrequested_input_skips_saves_and_gradient_work() {
    use crate::gradtrack::{RequestedInputs, RequestedVjp, SaveKind, SavedOrigin};
    use crate::ops::logsumexp::backward::{requested_save, requested_vjp};

    let options = ReduceOptions::all();
    let demand = RequestedInputs::from_ordinals(&[]);

    assert_eq!(
        requested_save(&options, demand, SavedOrigin::input(0)),
        SaveKind::None
    );
    assert_eq!(
        requested_save(&options, demand, SavedOrigin::output(0)),
        SaveKind::None
    );
    assert!(
        requested_vjp(&options, RequestedVjp::new(demand, &[], &[]))
            .unwrap()
            .is_empty()
    );
}

#[test]
fn f64_keeps_low_bits_and_full_exponent_range() {
    for values in [
        [1.0 + 2.0f64.powi(-40), 1.0 + 2.0f64.powi(-39)],
        [1.0e300, 1.0e300],
        [-1.0e300, -1.0e300],
    ] {
        let input = tensor::<f64>(&[2], &values);
        let output = input.logsumexp_dim(0, false).unwrap();
        let actual = output.item::<f64>().unwrap();

        assert!(close::<f64>(actual, independent_lse(&values)));
        if (1.0..2.0).contains(&values[0]) {
            let rounded = tensor::<f32>(&[2], &values)
                .logsumexp_dim(0, false)
                .unwrap()
                .to_vec::<f32>()
                .unwrap()[0];
            assert_ne!(actual, f64::from(rounded));
        }
    }
}

#[test]
fn whole_negative_infinity_blocks_contribute_no_mass() {
    fn check<S: Fixture>() {
        let mut values = vec![f64::NEG_INFINITY; 3073];
        values[1030] = 1.0;
        values[2500] = 2.0;
        let input = tensor::<S>(&[3073], &values).requires_grad(true).unwrap();
        let output = input.logsumexp_dim(0, false).unwrap();

        assert!(close::<S>(
            output.to_vec::<S>().unwrap()[0].as_f64(),
            independent_lse(&[1.0, 2.0])
        ));

        output.backward().unwrap();
        let gradient = input.grad().unwrap().to_vec::<S>().unwrap();

        assert_eq!(
            gradient
                .iter()
                .filter(|value| value.as_f64() != 0.0)
                .count(),
            2
        );
    }
    check::<f64>();
    check::<F16>();
    check::<Bf16>();
}
