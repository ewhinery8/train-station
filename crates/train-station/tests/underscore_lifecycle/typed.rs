//! Seeded nonleaf updates preserve typed history and the old value's snapshot.

use train_station::{BackwardOptions, C64, Element, F16, Tensor};

fn real_nonleaf<E>(first: f64)
where
    E: Element + From<f64> + Into<f64>,
{
    let source = Tensor::from_slice(&[E::from(first), E::from(-2.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let factor = Tensor::from_slice(&[E::from(2.0), E::from(0.5)]).unwrap();
    let other = Tensor::from_slice(&[E::from(3.0), E::from(-4.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let mut middle = source.mul(&factor).unwrap();
    let alias = middle.clone();
    middle.mul_(&other).unwrap();

    assert!(!middle.is_leaf());
    assert!(middle.tracks_grad());
    assert_eq!(middle.dtype(), source.dtype());

    let bits = |tensor: &Tensor| {
        tensor
            .to_vec::<E>()
            .unwrap()
            .into_iter()
            .map(|value| {
                let value: f64 = value.into();
                value.to_bits()
            })
            .collect::<Vec<_>>()
    };

    assert_eq!(bits(&middle), [first * 6.0, 4.0].map(f64::to_bits));
    assert_eq!(bits(&alias), [first * 2.0, -1.0].map(f64::to_bits));

    middle
        .backward_with(
            BackwardOptions::new()
                .with_seed(Tensor::from_slice(&[E::from(0.25), E::from(-1.5)]).unwrap())
                .with_retain(false),
        )
        .unwrap();

    for (leaf, expected) in [(&source, [1.5, 3.0]), (&other, [first * 0.5, 1.5])] {
        let gradient = leaf.grad().unwrap();
        assert_eq!(gradient.dtype(), leaf.dtype());
        assert_eq!(gradient.device(), leaf.device());
        assert_eq!(gradient.shape(), leaf.shape());
        assert!(!gradient.tracks_grad());
        assert_eq!(bits(&gradient), expected.map(f64::to_bits));
    }

    assert!(alias.grad().is_none());
    assert_eq!(bits(&alias), [first * 2.0, -1.0].map(f64::to_bits));
}

#[test]
fn f64_nonleaf_mul_update_routes_a_nonuniform_seed_without_narrowing() {
    real_nonleaf::<f64>(1.0 + 1.0 / (1u64 << 40) as f64);
}

#[test]
fn f16_nonleaf_mul_update_routes_a_nonuniform_seed_in_the_primal_dtype() {
    real_nonleaf::<F16>(1.5);
}

#[test]
fn c64_nonleaf_mul_update_routes_a_conjugated_nonuniform_seed() {
    let source = Tensor::from_slice(&[C64::new(1.0, 2.0), C64::new(-3.0, 0.5)])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let factor = Tensor::from_slice(&[C64::new(2.0, 0.0), C64::new(0.5, 0.0)]).unwrap();
    let other = Tensor::from_slice(&[C64::new(3.0, 1.0), C64::new(-4.0, 2.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let mut middle = source.mul(&factor).unwrap();
    let alias = middle.clone();
    middle.mul_(&other).unwrap();

    assert!(!middle.is_leaf());
    assert!(middle.tracks_grad());
    assert_eq!(middle.dtype(), source.dtype());

    let bits = |tensor: &Tensor| {
        tensor
            .to_vec::<C64>()
            .unwrap()
            .into_iter()
            .map(|value| [value.re.to_bits(), value.im.to_bits()])
            .collect::<Vec<_>>()
    };

    let value = [C64::new(2.0, 14.0), C64::new(5.5, -4.0)];
    assert_eq!(
        bits(&middle),
        value.map(|value| [value.re.to_bits(), value.im.to_bits()])
    );

    middle
        .backward_with(
            BackwardOptions::new()
                .with_seed(
                    Tensor::from_slice(&[C64::new(0.25, -0.5), C64::new(-1.5, 0.25)]).unwrap(),
                )
                .with_retain(false),
        )
        .unwrap();

    for (leaf, expected) in [
        (&source, [C64::new(0.5, -3.5), C64::new(3.25, 1.0)]),
        (&other, [C64::new(-1.5, -2.0), C64::new(2.3125, 0.0)]),
    ] {
        let gradient = leaf.grad().unwrap();
        assert_eq!(gradient.dtype(), leaf.dtype());
        assert_eq!(gradient.device(), leaf.device());
        assert_eq!(gradient.shape(), leaf.shape());
        assert!(!gradient.tracks_grad());
        assert_eq!(
            bits(&gradient),
            expected.map(|value| [value.re.to_bits(), value.im.to_bits()])
        );
    }

    let old = [C64::new(2.0, 4.0), C64::new(-1.5, 0.25)];
    assert_eq!(
        bits(&alias),
        old.map(|value| [value.re.to_bits(), value.im.to_bits()])
    );
    assert!(alias.grad().is_none());
}
