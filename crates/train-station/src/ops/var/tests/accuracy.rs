//! Independent exact-rational progressions, range edges and adversarial layouts.

use crate::dtype::{BF16_DTYPE, Bf16, F16, F16_DTYPE, F64_DTYPE};
use crate::layout::Layout;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::row_walk::RowSource;
use crate::ops::shared::simd::Isa;
use crate::ops::var::VarOptions;
use crate::ops::var::kernels::typed_leaf::MomentRow;
use crate::ops::var::storage::{MomentFloat, MomentStorage};
use crate::tensor::Tensor;

fn acceptable(actual: f64, expected: f64, bound: f64) -> bool {
    actual.is_finite() && (actual - expected).abs() <= bound
}

#[test]
fn f64_moments_resolve_small_variance_at_a_large_offset_and_reject_faults() {
    for extent in [3usize, 5, 33, 513, 1025] {
        let center = (extent / 2) as f64;
        let input = Tensor::from_iter(
            (0..extent).map(|index| 2.0f64.powi(32) + (index as f64 - center) / 64.0),
            &[extent],
        )
        .unwrap();

        for correction in [0, 1] {
            // The exact squared deviations sum to n(n^2 - 1) / (12 * 64^2).
            // The integer numerator and denominator fit exactly in F64 for every case here.
            let numerator = extent * (extent * extent - 1);
            let denominator = 12 * 64 * 64 * (extent - correction);
            let variance = numerator as f64 / denominator as f64;

            for take_sqrt in [false, true] {
                let options = VarOptions::new(vec![0], false, correction);
                let output = if take_sqrt {
                    input.std_dims(&options)
                } else {
                    input.var_dims(&options)
                }
                .unwrap();

                let actual = output.to_vec::<f64>().unwrap()[0];
                let expected = if take_sqrt { variance.sqrt() } else { variance };
                let bound = expected * f64::EPSILON * 4.0;

                assert!(
                    acceptable(actual, expected, bound),
                    "{extent}, {correction}, {take_sqrt}: {actual} != {expected}"
                );
                assert!(!acceptable(expected * 1.001, expected, bound));
            }
        }
    }
}

#[test]
fn f64_and_half_keep_small_and_large_finite_moments() {
    // The variances stay representable even though a cast to F32 destroys the first row.
    let input = Tensor::from_slice(&[-2.0f64.powi(-500), 2.0f64.powi(-500)]).unwrap();
    let options = VarOptions::new(vec![0], false, 0);

    assert_eq!(
        input.var_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [2.0f64.powi(-1000)]
    );
    assert_eq!(
        input.std_dims(&options).unwrap().to_vec::<f64>().unwrap(),
        [2.0f64.powi(-500)]
    );

    for dtype in [&F16_DTYPE, &BF16_DTYPE] {
        let smallest = if dtype.identity() == F16_DTYPE.identity() {
            2.0f64.powi(-24)
        } else {
            2.0f64.powi(-133)
        };
        let input = Tensor::from_slice(&[smallest, -smallest])
            .unwrap()
            .cast(dtype)
            .unwrap();

        assert_eq!(
            input
                .var_dims(&options)
                .unwrap()
                .cast(&F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [0.0]
        );

        // Equal large half inputs must remain constant when their sum exceeds half range.
        let input = Tensor::from_slice(&[30000.0f64, 30000.0, 30000.0, 30000.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        assert_eq!(
            input
                .std_dims(&options)
                .unwrap()
                .cast(&F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [0.0]
        );

        let input = Tensor::from_slice(&[-300.0f64, 300.0])
            .unwrap()
            .cast(dtype)
            .unwrap();

        assert_eq!(
            input
                .std_dims(&options)
                .unwrap()
                .cast(&F64_DTYPE)
                .unwrap()
                .to_vec::<f64>()
                .unwrap(),
            [300.0]
        );
    }
}

fn check_layouts<E: MomentStorage>() {
    let values: Vec<E> = (0..8192)
        .map(|index| E::compress(E::Float::from_f64((index % 17) as f64 / 8.0)))
        .collect();
    let bytes = size_of::<E>();
    for extent in [1, 5, 33, 65, 513, 1025] {
        let layouts = [
            Layout::with_offset_strides(
                &[3, extent],
                bytes,
                &[(extent * bytes) as isize, bytes as isize],
                bytes,
            )
            .unwrap(),
            Layout::with_offset_strides(
                &[3, extent],
                bytes,
                &[bytes as isize, (3 * bytes) as isize],
                bytes,
            )
            .unwrap(),
            Layout::with_offset_strides(
                &[3, extent],
                extent * bytes,
                &[0, -(bytes as isize)],
                bytes,
            )
            .unwrap(),
            Layout::with_offset_strides(&[3, extent], bytes, &[bytes as isize, 0], bytes).unwrap(),
        ];

        for layout in &layouts {
            let plan =
                Reduction::prepare(layout.shape(), &ReduceOptions::new(vec![1], false)).unwrap();
            let source = RowSource {
                ptr: values.as_ptr().cast(),
                layout,
                plan: &plan,
            };

            for row in 0..3 {
                let scalar = MomentRow::<E>::new(source, row, None);
                let mean = scalar.mean();
                let squares = scalar.sum(Some(mean));

                for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
                    if !isa.host_available() {
                        continue;
                    }

                    let leaf = MomentRow::<E>::new(source, row, Some(isa));
                    assert_eq!(leaf.mean().to_f64().to_bits(), mean.to_f64().to_bits());
                    assert_eq!(
                        leaf.sum(Some(mean)).to_f64().to_bits(),
                        squares.to_f64().to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn typed_leaves_preserve_offsets_transposes_negative_and_repeated_strides() {
    check_layouts::<f64>();
    check_layouts::<F16>();
    check_layouts::<Bf16>();
}
