//! Repeated edges and published gradients retain their storage dtype and rounding.

use train_station::{BackwardOptions, Bf16, C64, C128, Element, F16, Tensor};

fn half_accumulation<E>(small: f32, expected_bits: [[u16; 3]; 2], bits: fn(E) -> u16)
where
    E: Element + From<f32> + Into<f32>,
{
    let source = Tensor::from_slice(&[E::from(0.5), E::from(-1.5), E::from(2.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let left = [1.0, 1.0, -1.0];
    let right = [small, 3.0 * small, small];
    let output = source
        .mul(&Tensor::from_slice(&left.map(E::from)).unwrap())
        .unwrap()
        .add(
            &source
                .mul(&Tensor::from_slice(&right.map(E::from)).unwrap())
                .unwrap(),
        )
        .unwrap();
    let round = |value: f32| -> f32 { E::from(value).into() };
    let mut published: Option<[f32; 3]> = None;
    let mut snapshot = None;

    for (pass, seed) in [[1.0, 1.0, -1.0], [small; 3]].into_iter().enumerate() {
        // Products round into the primal dtype; each sum widens both stored halves to F32.
        let incoming: [f32; 3] = std::array::from_fn(|index| {
            round(round(seed[index] * left[index]) + round(seed[index] * right[index]))
        });

        let expected = match published {
            None => incoming,
            Some(previous) => std::array::from_fn(|index| round(previous[index] + incoming[index])),
        };
        published = Some(expected);
        let expected = expected.map(|value| bits(E::from(value)));

        assert_eq!(
            expected, expected_bits[pass],
            "independent rounding fixture"
        );

        output
            .backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::from_slice(&seed.map(E::from)).unwrap())
                    .with_retain(pass == 0),
            )
            .unwrap();
        let gradient = source.grad().unwrap();
        assert_eq!(gradient.dtype(), source.dtype());
        assert_eq!(gradient.device(), source.device());
        assert_eq!(gradient.shape(), source.shape());
        assert!(!gradient.tracks_grad());
        assert_eq!(
            gradient
                .to_vec::<E>()
                .unwrap()
                .into_iter()
                .map(bits)
                .collect::<Vec<_>>(),
            expected
        );

        if pass == 0 {
            snapshot = Some(gradient);
        }
    }

    assert_eq!(
        snapshot
            .unwrap()
            .to_vec::<E>()
            .unwrap()
            .into_iter()
            .map(bits)
            .collect::<Vec<_>>(),
        expected_bits[0],
        "the second publication preserves the first snapshot"
    );
}

#[test]
fn f16_repeated_edges_and_published_gradient_round_each_sum_in_f32() {
    half_accumulation::<F16>(
        1.0 / 2048.0,
        [[0x3c00, 0x3c02, 0x3bff], [0x3c00, 0x3c03, 0x3bfe]],
        F16::to_bits,
    );
}

#[test]
fn bf16_repeated_edges_and_published_gradient_round_each_sum_in_f32() {
    half_accumulation::<Bf16>(
        1.0 / 256.0,
        [[0x3f80, 0x3f82, 0x3f7f], [0x3f80, 0x3f83, 0x3f7e]],
        Bf16::to_bits,
    );
}

macro_rules! complex_accumulation {
    ($name:ident, $element:ident) => {
        #[test]
        fn $name() {
            let source = Tensor::from_slice(&[$element::new(1.0, 2.0), $element::new(-3.0, 0.5)])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let left =
                Tensor::from_slice(&[$element::new(2.0, 1.0), $element::new(-1.0, 2.0)]).unwrap();
            let right =
                Tensor::from_slice(&[$element::new(-0.5, 2.0), $element::new(0.5, -1.0)]).unwrap();
            let output = source
                .mul(&left)
                .unwrap()
                .add(&source.mul(&right).unwrap())
                .unwrap();
            let bits = |tensor: &Tensor| {
                tensor
                    .to_vec::<$element>()
                    .unwrap()
                    .into_iter()
                    .map(|value| [value.re.to_bits(), value.im.to_bits()])
                    .collect::<Vec<_>>()
            };
            let mut snapshot = None;

            // Each branch contributes seed * conj(factor), with exactly representable components.
            for (pass, (seed, expected)) in [
                (
                    [$element::new(0.5, -2.0), $element::new(-1.0, 0.25)],
                    [$element::new(-5.25, -4.5), $element::new(0.75, 0.875)],
                ),
                (
                    [$element::new(1.0, 0.5), $element::new(-0.5, -2.0)],
                    [$element::new(-2.25, -6.75), $element::new(-1.0, 2.375)],
                ),
            ]
            .into_iter()
            .enumerate()
            {
                output
                    .backward_with(
                        BackwardOptions::new()
                            .with_seed(Tensor::from_slice(&seed).unwrap())
                            .with_retain(pass == 0),
                    )
                    .unwrap();
                let gradient = source.grad().unwrap();
                assert_eq!(gradient.dtype(), source.dtype());
                assert_eq!(gradient.device(), source.device());
                assert_eq!(gradient.shape(), source.shape());
                assert!(!gradient.tracks_grad());
                assert_eq!(
                    bits(&gradient),
                    expected.map(|value| [value.re.to_bits(), value.im.to_bits()])
                );

                if pass == 0 {
                    snapshot = Some(gradient);
                }
            }

            let first = [$element::new(-5.25, -4.5), $element::new(0.75, 0.875)];
            assert_eq!(
                bits(&snapshot.unwrap()),
                first.map(|value| [value.re.to_bits(), value.im.to_bits()])
            );
        }
    };
}

complex_accumulation!(c64_repeated_edges_accumulate_into_a_published_gradient, C64);
complex_accumulation!(
    c128_repeated_edges_accumulate_into_a_published_gradient,
    C128
);
