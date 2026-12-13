//! Log-softmax statistics: direct rounding with the retained strided VJP, and empty public outputs.

pub(super) mod configuration;

use super::LogSoftmaxStatistics;
use crate::ops::{LogSoftmax, shared::tests::test_support::bits};
use crate::{BackwardOptions, Tensor};

#[test]
fn statistics_preserve_direct_rounding_and_retained_strided_vjp() {
    for population in 0..4 {
        for extent in [1, 7, 64, 1023, 1024, 1025, 3073] {
            let data: Vec<_> = (0..extent * 3)
                .map(|index| match population {
                    0 => (index % 17) as f32 - 8.25,
                    1 if index % 7 == 0 => 1e8,
                    1 => (index % 17) as f32 - 8.25,
                    2 => {
                        if index % 2 == 0 {
                            1e4
                        } else {
                            -1e4
                        }
                    }
                    _ => [f32::NEG_INFINITY, 1.0, f32::INFINITY, f32::NAN, -0.0][index % 5],
                })
                .collect();
            let make = || {
                Tensor::from_slice(&data)
                    .unwrap()
                    .reshape(&[extent, 3])
                    .unwrap()
                    .transpose(0, 1)
                    .unwrap()
                    .requires_grad(true)
                    .unwrap()
            };

            let compact_input = make();
            let direct_input = make();

            let compact = compact_input.log_softmax(-1).unwrap();
            let direct = direct_input.apply(LogSoftmax::new(-1)).unwrap();

            assert_eq!(bits(&compact), bits(&direct));
            let seed = Tensor::from_iter(
                (0..extent * 3).map(|index| (index % 11) as f32 * 0.125 - 0.75),
                &[extent, 3],
            )
            .unwrap()
            .transpose(0, 1)
            .unwrap();

            for pass in 0..2 {
                compact
                    .backward_with(BackwardOptions {
                        seed: Some(seed.clone()),
                        retain: pass == 0,
                    })
                    .unwrap();
                direct
                    .backward_with(BackwardOptions {
                        seed: Some(seed.clone()),
                        retain: pass == 0,
                    })
                    .unwrap();

                assert_eq!(
                    bits(&compact_input.grad().unwrap()),
                    bits(&direct_input.grad().unwrap())
                );
            }
        }
    }
}

#[test]
fn empty_public_output_still_initializes_every_statistics_row() {
    let input = Tensor::zeros(&[3, 0]).unwrap().requires_grad(true).unwrap();
    let (output, statistics) = input.apply(LogSoftmaxStatistics::new(1)).unwrap();

    assert!(output.to_vec::<f32>().unwrap().is_empty());
    assert_eq!(statistics.to_vec::<f32>().unwrap(), [f32::NEG_INFINITY; 6]);

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::zeros(&[3, 0]).unwrap()),
            retain: false,
        })
        .unwrap();

    assert!(input.grad().unwrap().to_vec::<f32>().unwrap().is_empty());
}
