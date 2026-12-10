//! Independent-row tiles and planted faults against an independent literal fixture.

use crate::dtype::{Bf16, F16};
use crate::ops::min::tiles::Real;
use crate::ops::shared::reduction::ReduceOptions;
use crate::ops::shared::simd::Isa;
use crate::tensor::Tensor;

#[test]
fn independent_real_tiles_keep_each_rows_first_nan_or_duplicate() {
    independent::<f64>();
    independent::<F16>();
    independent::<Bf16>();
}

fn independent<E: Real>() {
    for isa in [None, Some(Isa::Sse), Some(Isa::Avx2)] {
        if !Isa::optional_available(isa) {
            continue;
        }

        let width = E::width(isa);
        let stride = width + 3;
        let mut storage = vec![E::from_number(3.0); 1 + 9 * stride];

        for minimum in [true, false] {
            storage.fill(E::from_number(3.0));
            for lane in 0..width {
                let winner = if lane % 2 == 0 {
                    f64::NAN
                } else if minimum {
                    -9.0
                } else {
                    9.0
                };
                storage[1 + 2 * stride + lane] = E::from_number(winner);
                storage[1 + 8 * stride + lane] = E::from_number(winner);
            }

            // SAFETY: the offset array covers all nine stride-separated vectors;
            // the nonzero extent and the selected host ISA were established above.
            let indices =
                unsafe { E::independent(storage.as_ptr().add(1), (9, stride), (minimum, isa)) };
            assert_eq!(&indices[..width], &[2; 8][..width]);
        }
    }
}

#[test]
fn literal_oracle_rejects_value_index_and_tie_gradient_faults_for_every_new_dtype() {
    faults::<f64>();
    faults::<F16>();
    faults::<Bf16>();
}

fn faults<E: Real>() {
    let input = Tensor::from_slice(&[
        E::from_number(1.0),
        E::from_number(1.0),
        E::from_number(4.0),
    ])
    .unwrap()
    .requires_grad(true)
    .unwrap();
    let mut values = Vec::new();
    let mut gradients = Vec::new();

    for reduce in [Tensor::min_dims, Tensor::max_dims] {
        input.zero_grad().unwrap();
        let result = reduce(&input, &ReduceOptions::all()).unwrap();
        values.push(result.to_vec::<E>().unwrap()[0].number());

        result
            .backward_with(crate::gradtrack::BackwardOptions {
                seed: Some(Tensor::from_iter([E::from_number(6.0)], &[]).unwrap()),
                ..crate::gradtrack::BackwardOptions::default()
            })
            .unwrap();

        gradients.extend(
            input
                .grad()
                .unwrap()
                .to_vec::<E>()
                .unwrap()
                .into_iter()
                .map(Real::number),
        );
    }

    let indices = [
        input
            .argmin(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap()[0],
        input
            .argmax(Some(0), false)
            .unwrap()
            .to_vec::<i64>()
            .unwrap()[0],
    ];

    let accepts = |values: &[f64], indices: &[i64], gradients: &[f64]| {
        values == [1.0, 4.0] && indices == [0, 2] && gradients == [3.0, 3.0, 0.0, 0.0, 0.0, 6.0]
    };

    assert!(accepts(&values, &indices, &gradients));
    assert!(!accepts(&[2.0, 4.0], &indices, &gradients));
    assert!(!accepts(&values, &[1, 2], &gradients));
    assert!(!accepts(&values, &indices, &[6.0, 0.0, 0.0, 0.0, 0.0, 6.0]));
}

#[test]
fn real_extrema_metadata_reports_comparison_width_and_scalar_fallback() {
    metadata::<f64>();
    metadata::<F16>();
    metadata::<Bf16>();
}

fn metadata<E: Real>() {
    use crate::kernel::{ConfigurationQuery, IsaLane, KernelSignature};
    use crate::operation::{Numerics, TensorSpec};
    use crate::runtime::CPU_DEVICE;

    let input = Tensor::from_slice(&[E::from_number(1.0); 32]).unwrap();
    let output = Tensor::from_iter([E::from_number(1.0)], &[]).unwrap();
    let inputs = [TensorSpec::new(
        E::descriptor().identity(),
        input.layout(),
        CPU_DEVICE,
    )];
    let outputs = [TensorSpec::new(
        E::descriptor().identity(),
        output.layout(),
        CPU_DEVICE,
    )];
    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };
    let query = ConfigurationQuery::new(signature, None, 1);

    for isa in [
        IsaLane::Scalar,
        IsaLane::Sse,
        IsaLane::Avx2,
        IsaLane::Avx512,
    ] {
        let selected = if cfg!(target_arch = "x86_64") && isa != IsaLane::Avx512 {
            isa
        } else {
            IsaLane::Scalar
        };

        let bytes = size_of::<E>().max(4);
        let width = selected.lanes(bytes) as u16;

        let configurations =
            crate::ops::min::extreme_configurations(&ReduceOptions::all(), query, isa);
        assert!(!configurations.is_empty());

        for configuration in configurations.as_slice() {
            assert_eq!(configuration.isa(), selected);
            assert_eq!(configuration.tile_n(), width);
            assert_eq!(configuration.work().dtype_bytes(), bytes as u16);
            assert_eq!(configuration.work().lane_width(), width);
        }
    }
}
