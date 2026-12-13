//! Distribution domains, endpoints, zero draws and exact wide-interval integer sampling.
use super::*;

#[test]
fn distribution_domains_endpoints_zero_draw_and_predeclared_sanity() {
    for dist in [
        Distribution::new(f64::NAN, 1.0),
        Distribution::new(0.0, -1.0),
        Distribution::new(0.0, f64::INFINITY),
    ] {
        assert!(Tensor::uniform(&[0], KEY, dist).is_err());
        assert!(Tensor::normal(&[0], KEY, dist).is_err());
    }

    assert!(
        Tensor::uniform(
            &[1],
            KEY,
            Distribution::new(f64::from(f32::MAX), f64::from(f32::MAX))
        )
        .is_err()
    );

    for dist in [
        Distribution::new(f64::from(1e20f32), 1.0),
        Distribution::new(-1.0, 2.0),
        Distribution::new(-f64::from(f32::from_bits(1)), f64::from(f32::from_bits(1))),
    ] {
        for value in Tensor::uniform(&[8193], KEY, dist)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
        {
            assert!(f64::from(value) >= dist.loc());
            assert!(f64::from(value) - dist.loc() < dist.scale());
        }
    }

    let zeros = Tensor::normal(&[7], GeneratorState::new(0).with_counter(0), UNIT)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    assert!(zeros.iter().all(|value| value.is_finite()));

    for op in [Tensor::uniform, Tensor::normal] {
        let values = op(&[17], KEY, Distribution::new(-0.0, 0.0))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!(
            values
                .iter()
                .all(|value| value.to_bits() == (-0.0f32).to_bits())
        );
    }

    // Fixed seed/count and thresholds, declared before running. These detect gross stream
    // mapping/distribution faults, not certify arbitrary statistical independence.
    let uniform = Tensor::uniform(&[65536], KEY, UNIT)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let mean = uniform.iter().map(|&value| f64::from(value)).sum::<f64>() / 65536.0;
    assert!((mean - 0.5).abs() < 0.01);

    let normal = Tensor::normal(&[65536], KEY, UNIT)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();
    let mean = normal.iter().map(|&value| f64::from(value)).sum::<f64>() / 65536.0;
    let variance = normal
        .iter()
        .map(|&value| (f64::from(value) - mean).powi(2))
        .sum::<f64>()
        / 65536.0;

    assert!(mean.abs() < 0.025 && (variance - 1.0).abs() < 0.04);
}

#[test]
fn integer_sampling_wide_intervals_permutations_and_sanity() {
    for range in [
        IntegerRange::new(0, 10),
        IntegerRange::new(i64::MIN, i64::MAX),
        IntegerRange::new(i64::MAX - 3, i64::MAX),
        IntegerRange::new(-7, 5),
    ] {
        let first = Tensor::randint(&[257, 257], KEY, range)
            .unwrap()
            .to_vec::<i64>()
            .unwrap();
        assert!(
            first
                .iter()
                .all(|&value| range.low() <= value && value < range.high())
        );
        assert_eq!(
            first,
            Tensor::randint(&[66049], KEY, range)
                .unwrap()
                .to_vec::<i64>()
                .unwrap()
        );
        assert_eq!(
            &first[31..],
            Tensor::randint(&[66018], KEY.advance(31).unwrap(), range)
                .unwrap()
                .to_vec::<i64>()
                .unwrap()
        );
    }

    for n in [0, 1, 2, 3, 17, 65537] {
        let values = Tensor::randperm(n, KEY).unwrap().to_vec::<i64>().unwrap();
        assert_eq!(
            values,
            Tensor::randperm(n, KEY).unwrap().to_vec::<i64>().unwrap()
        );
        let mut sorted = values.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n as i64).collect::<Vec<_>>());
        if n > 2 {
            assert_ne!(
                values,
                Tensor::randperm(n, KEY.advance(n as u64).unwrap())
                    .unwrap()
                    .to_vec::<i64>()
                    .unwrap()
            );
        }
    }

    assert!(Tensor::randperm(usize::MAX, KEY).is_err());
    assert!(Tensor::randint(&[0], KEY, IntegerRange::new(1, 1)).is_err());

    let values = Tensor::randint(&[65536], KEY, IntegerRange::new(0, 7))
        .unwrap()
        .to_vec::<i64>()
        .unwrap();

    let mut counts = [0usize; 7];
    for value in values {
        counts[value as usize] += 1;
    }

    assert!(counts.iter().all(|&count| count > 8500 && count < 10200));
}
