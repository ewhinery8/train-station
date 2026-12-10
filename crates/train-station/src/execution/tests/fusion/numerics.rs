//! Bitwise special-value, seeded-VJP and shared-graph fusion controls.
use super::{bits, runtime};
use crate::{BackwardOptions, CpuFeatures, Tensor};

/// The first NaN operand in logical order, quieted; zero times infinity is the default NaN.
fn mul_rule(left: u32, right: u32) -> u32 {
    let nan = |bits: u32| bits << 1 > 0xff00_0000;
    let infinite = |bits: u32| bits << 1 == 0xff00_0000;
    let zero = |bits: u32| bits << 1 == 0;

    if nan(left) {
        left | 0x0040_0000
    } else if nan(right) {
        right | 0x0040_0000
    } else if (infinite(left) && zero(right)) || (zero(left) && infinite(right)) {
        0xffc0_0000
    } else {
        (f32::from_bits(left) * f32::from_bits(right)).to_bits()
    }
}

#[test]
fn fused_mul_nan_bits_follow_the_logical_rule_on_every_isa_and_team() {
    let specials = [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x8000_0001,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0001,
        0xffc0_0002,
        0x7f80_0001,
        0xff80_0002,
        0x7fc0_0000,
        0xffc0_0000,
        0x3fc0_0000,
        0xc040_0000,
    ];

    let pairs: Vec<(u32, u32)> = specials
        .iter()
        .flat_map(|&left| specials.iter().map(move |&right| (left, right)))
        .collect();

    // Longer than one fused tile row and not a multiple of any lane width or of 196.
    let n = 2051;
    let window: Vec<_> = (0..n)
        .map(|index| pairs[(index * 3) % pairs.len()])
        .collect();

    for workers in [1, 2, 4] {
        for features in [
            CpuFeatures::none(),
            CpuFeatures::none().with_sse2(true),
            CpuFeatures::detect().with_avx512f(false),
            CpuFeatures::detect(),
        ] {
            let runtime = runtime(true, workers, features);
            runtime.enter(|| {
                let x = Tensor::from_iter(window.iter().map(|pair| f32::from_bits(pair.0)), &[n])
                    .unwrap();
                let y = Tensor::from_iter(window.iter().map(|pair| f32::from_bits(pair.1)), &[n])
                    .unwrap();
                // Mul feeding a negation, then a negation feeding a Mul: both orders of the
                // fused tile body, with the product's NaN sign visible through the negation.
                let product_then_negate = x.mul(&y).unwrap().neg().unwrap();
                let negate_then_product = x.neg().unwrap().mul(&y).unwrap();

                for (output, expected) in [
                    (
                        product_then_negate,
                        window
                            .iter()
                            .map(|&(left, right)| mul_rule(left, right) ^ 0x8000_0000)
                            .collect::<Vec<_>>(),
                    ),
                    (
                        negate_then_product,
                        window
                            .iter()
                            .map(|&(left, right)| mul_rule(left ^ 0x8000_0000, right))
                            .collect::<Vec<_>>(),
                    ),
                ] {
                    runtime.clear_selected_paths();
                    let inputs = [&x, &y];
                    let fused = output
                        .executable()
                        .unwrap()
                        .run(&runtime, &inputs)
                        .unwrap()
                        .remove(0);

                    assert_eq!(bits(&fused), expected, "workers={workers} {features:?}");

                    let paths = runtime.selected_paths();
                    assert_eq!(paths.len(), 1);
                    assert_eq!(paths[0].name, "interpreted_tile");
                }
            });
        }
    }
}

#[test]
fn nonfinite_sign_rounding_and_layout_only_seeded_vjp_are_invariant() {
    let literals = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0xffc01234),
        f32::from_bits(0x7fa01234),
        f32::from_bits(0x3f800001),
    ];

    let mut forward = None;
    let mut gradients = None;
    for enabled in [false, true] {
        let runtime = runtime(enabled, 4, CpuFeatures::detect());
        runtime.enter(|| {
            let x = Tensor::from_iter(
                (0..1025).map(|index| literals[index % literals.len()]),
                &[1025],
            )
            .unwrap();
            let one = Tensor::ones(&[1025]).unwrap();
            let output = x
                .mul(&one)
                .unwrap()
                .neg()
                .unwrap()
                .neg()
                .unwrap()
                .sub(&one)
                .unwrap();

            let output = if enabled {
                output
                    .executable()
                    .unwrap()
                    .run(&runtime, &[&x, &one])
                    .unwrap()
                    .remove(0)
            } else {
                output
            };

            let actual = bits(&output);
            if let Some(expected) = &forward {
                assert_eq!(&actual, expected);
            } else {
                forward = Some(actual);
            }

            let x = Tensor::ones(&[1025]).unwrap().requires_grad(true).unwrap();
            let y = Tensor::ones(&[1025]).unwrap().requires_grad(true).unwrap();
            let output = x
                .add(&y)
                .unwrap()
                .neg()
                .unwrap()
                .neg()
                .unwrap()
                .add(&y)
                .unwrap();
            let seed = Tensor::from_iter(
                (0..1025).map(|index| literals[index % literals.len()]),
                &[1025],
            )
            .unwrap();

            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let actual = (bits(&x.grad().unwrap()), bits(&y.grad().unwrap()));
            if let Some(expected) = &gradients {
                assert_eq!(&actual, expected);
            } else {
                gradients = Some(actual);
            }
        });
    }
}

#[test]
fn shared_diamond_ladder_discovers_realizes_differentiates_and_drops_without_path_enumeration() {
    // 200 stacked diamonds have 2^200 paths; every phase must visit nodes and edges once.
    let runtime = runtime(true, 2, CpuFeatures::detect());
    runtime.enter(|| {
        let n = 2049;
        let two = Tensor::from_iter(std::iter::repeat_n(2.0f32, n), &[n]).unwrap();

        let ladder = |x: &Tensor| {
            let mut value = x.clone();
            for _ in 0..200 {
                let left = value.mul(&two).unwrap();
                let right = value.neg().unwrap();
                value = left.add(&right).unwrap();
            }
            value
        };

        let x = Tensor::from_iter((0..n).map(|index| (index % 7) as f32 - 3.0), &[n]).unwrap();
        let expected: Vec<u32> = (0..n)
            .map(|index| ((index % 7) as f32 - 3.0).to_bits())
            .collect();

        let output = ladder(&x);
        let artifact = output.executable().unwrap();
        assert!(artifact.plan().operation_count() <= 64);
        assert_eq!(bits(&output), expected);

        let fresh = Tensor::from_iter((0..n).map(|index| (index % 5) as f32 + 1.0), &[n]).unwrap();
        let again = ladder(&fresh);
        assert_eq!(
            bits(&again),
            (0..n)
                .map(|index| ((index % 5) as f32 + 1.0).to_bits())
                .collect::<Vec<_>>()
        );

        let x = x.requires_grad(true).unwrap();
        let tracked = ladder(&x);
        let seed = Tensor::from_iter((0..n).map(|index| (index % 3) as f32 - 1.0), &[n]).unwrap();

        tracked
            .backward_with(BackwardOptions {
                seed: Some(seed.clone()),
                retain: false,
            })
            .unwrap();

        assert_eq!(bits(&x.grad().unwrap()), bits(&seed));
        drop((output, again, tracked, artifact));
    });
}
