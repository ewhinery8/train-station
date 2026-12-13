//! Independent real-coordinate expectations for zero-divisor cases.
use super::{Scenario, add, encode, input};
use crate::Fixture;
pub(super) fn zero_division(narrow: bool, sign: usize, layout: usize) -> Scenario {
    let minimum = if narrow {
        f64::from(f32::from_bits(1))
    } else {
        f64::from_bits(1)
    };

    let components = [
        0.0,
        -0.0,
        1.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        minimum,
        -minimum,
    ];

    let values: Vec<_> = components
        .iter()
        .flat_map(|&re| components.map(|im| (re, im)))
        .collect();

    let count = values.len();
    let shape = [count];
    let broadcast = layout == 2;
    let right_shape = if broadcast { vec![] } else { shape.to_vec() };

    let zero = (
        if sign & 1 == 0 { 0.0 } else { -0.0 },
        if sign & 2 == 0 { 0.0 } else { -0.0 },
    );
    let divisors = vec![zero; if broadcast { 1 } else { count }];

    let seeds: Vec<_> = (0..count)
        .map(|i| {
            [
                (0.5, -0.75),
                (-0.25, 1.5),
                (0.0, -0.0),
                (0.0, 0.0),
                (-0.0, 0.0),
                (-0.0, -0.0),
                (f64::INFINITY, -1.0),
                (1.0, f64::NAN),
                (f64::NEG_INFINITY, f64::INFINITY),
                (f64::NAN, f64::NEG_INFINITY),
            ][i % 10]
        })
        .collect();

    let out: Vec<_> = values
        .iter()
        .map(|&(re, im)| (re / 0.0, im / 0.0))
        .collect();
    let mut ga: Vec<_> = seeds.iter().map(|&(re, im)| (re / 0.0, im / 0.0)).collect();
    let mut gb = vec![(0.0, 0.0); divisors.len()];
    for (i, (&(re, im), &(sr, si))) in values.iter().zip(&seeds).enumerate() {
        // Preserve the pinned derivative's evaluation order using real coordinates:
        // -seed * conjugate((left / right) / right), not seed times a reciprocal.
        let (real, imaginary) = ((re / 0.0) / 0.0, (im / 0.0) / 0.0);
        let gradient = (
            (-sr) * real - (-si) * (-imaginary),
            (-sr) * (-imaginary) + (-si) * real,
        );

        if broadcast {
            add(&mut gb[0], gradient);
        } else {
            gb[i] = gradient;
        }
    }

    let left = input("left", &values, &shape, narrow, layout == 1);
    let right = input("right", &divisors, &right_shape, narrow, false);

    let left_shape = if layout == 1 {
        ga.insert(0, (0.0, 0.0));
        vec![count + 1]
    } else {
        shape.to_vec()
    };

    Scenario {
        name: format!(
            "complex_{}_zero_s{sign}_layout{layout}",
            if narrow { "c64" } else { "c128" }
        ),
        fixture: Fixture::new(vec![left.0, right.0], vec![left.1, right.1]),
        output: encode(&out, &shape, narrow),
        gradients: vec![
            encode(&ga, &left_shape, narrow),
            encode(&gb, &right_shape, narrow),
        ],
        seed: encode(&seeds, &shape, narrow),
        attributes: vec![],
        narrow,
    }
}
