//! Promoted integer/Bool rows retain the F32 tree without a conversion tensor.

use crate::dtype::{Bool, Element, F32_DTYPE};
use crate::kernel::{ConfigurationQuery, DispatchMode, IsaLane, KernelSignature};
use crate::layout::SliceRange;
use crate::operation::{Numerics, TensorSpec};
use crate::ops::shared::int::engine::IntElement;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, Runtime};
use crate::tensor::Tensor;

fn bits(input: &Tensor, options: &ReduceOptions) -> Vec<u32> {
    let output = input.logsumexp_dims(options).unwrap();
    assert_eq!(output.dtype().identity(), F32_DTYPE.identity());
    assert!(!output.tracks_grad());

    output
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

fn check_integer<T: IntElement + Element>() {
    for extent in [0, 1, 3, 15, 17, 63, 65, 1023, 1025] {
        let values: Vec<T> = (0..4 * (extent + 1))
            .map(|index| T::saturating_from((index % 9) as i128 - 4))
            .collect();
        let float_values: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
        let view = |tensor: Tensor| {
            tensor
                .reshape(&[4, extent + 1])
                .unwrap()
                .slice(1, SliceRange::new(1, extent + 1))
                .unwrap()
                .transpose(0, 1)
                .unwrap()
        };

        let input = view(Tensor::from_slice(&values).unwrap());
        let reference = view(Tensor::from_slice(&float_values).unwrap());
        let options = ReduceOptions::new([0], false);

        assert_eq!(bits(&input, &options), bits(&reference, &options));
    }

    for value in [
        T::MIN,
        T::saturating_from(16_777_217),
        T::saturating_from(i128::MAX),
    ] {
        let input = Tensor::from_slice(&[value]).unwrap().reshape(&[]).unwrap();
        assert_eq!(
            bits(&input, &ReduceOptions::all()),
            [value.to_f32().to_bits()]
        );
    }
}

#[test]
fn all_integer_widths_promote_before_reduction_at_layout_and_rounding_boundaries() {
    check_integer::<i8>();
    check_integer::<u8>();
    check_integer::<i16>();
    check_integer::<u16>();
    check_integer::<i32>();
    check_integer::<u32>();
    check_integer::<i64>();
    check_integer::<u64>();
    check_integer::<i128>();
    check_integer::<u128>();
}

#[test]
fn bool_empty_broadcast_and_multi_axis_rows_have_independent_values_and_no_gradient() {
    let input = Tensor::from_slice(&[Bool(0), Bool(1), Bool(0)])
        .unwrap()
        .reshape(&[1, 3])
        .unwrap()
        .expand(&[4, 3])
        .unwrap();

    for (actual, expected) in input
        .logsumexp_dim(0, true)
        .unwrap()
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .zip([4.0f32.ln(), 1.0 + 4.0f32.ln(), 4.0f32.ln()])
    {
        assert!((actual - expected).abs() <= 2e-6 * expected.abs().max(1.0));
    }

    let actual = input
        .logsumexp_dims(&ReduceOptions::all())
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0];
    let expected = (8.0 + 4.0 * 1.0f64.exp()).ln() as f32;
    assert!((actual - expected).abs() <= 2e-6 * expected.abs().max(1.0));
    assert!((0.0f32 - expected).abs() > 2e-6 * expected.abs().max(1.0));

    let empty = Tensor::from_slice::<Bool>(&[])
        .unwrap()
        .reshape(&[2, 0, 3])
        .unwrap();
    assert_eq!(
        empty
            .logsumexp_dim(1, false)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [f32::NEG_INFINITY; 6]
    );
}

#[test]
fn integral_scalar_sse_avx2_and_worker_schedules_keep_the_same_canonical_bits() {
    let options = ReduceOptions::new([1], false);
    let values: Vec<i64> = (0..4 * 1025).map(|index| index as i64 % 17 - 8).collect();
    let input = Tensor::from_slice(&values)
        .unwrap()
        .reshape(&[4, 1025])
        .unwrap();
    let output = input.logsumexp_dims(&options).unwrap();
    let expected = bits(&input, &options);
    let inputs = [TensorSpec::new(
        input.dtype().identity(),
        input.layout(),
        CPU_DEVICE,
    )];
    let outputs = [TensorSpec::new(
        F32_DTYPE.identity(),
        output.layout(),
        CPU_DEVICE,
    )];
    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };
    let mut executed = 0;
    for (isa, suffix, lane) in [
        (None, "scalar", IsaLane::Scalar),
        (Some(Isa::Sse), "sse", IsaLane::Sse),
        (Some(Isa::Avx2), "avx2", IsaLane::Avx2),
    ] {
        if isa.is_some_and(|isa| !isa.host_available()) {
            continue;
        }

        let name = format!("logsumexp_cpu_{suffix}");
        let configurations = super::super::configurations(
            &options,
            ConfigurationQuery::new(signature, None, 4),
            lane,
        );

        for configuration in configurations.as_slice() {
            let runtime = Runtime::builder()
                .install(BuiltinCpuProvider)
                .unwrap()
                .dispatch_mode(DispatchMode::force_schedule(
                    (&name, "1.0.0"),
                    (configuration.identity().name(), configuration.workers()),
                ))
                .build()
                .unwrap();

            let actual = runtime.enter(|| {
                let input = Tensor::from_slice(&values)
                    .unwrap()
                    .reshape(&[4, 1025])
                    .unwrap();
                bits(&input, &options)
            });
            assert_eq!(actual, expected, "{name} {configuration:?}");
            executed += 1;
        }
    }

    assert!(executed > 0);
}
