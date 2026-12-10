//! The planted faults only a complex leaf can show on the C64-source table: an imaginary part
//! that is not positive zero on a real target's gradient, a dropped, swapped or half-precision
//! component on a C128 gradient, a gradient at the wrong width, a component compared as a word
//! (any NaN equals any NaN only per component), and the routing through a real candidate worker.
use super::super::Seed;
use super::super::oracle::BINARY16;
use super::super::scenarios_c64::scenarios_c64;
use crate::correctness::cast_gradient_typed::tests::c64::scenario_c64;
use crate::correctness::cast_gradient_typed::tests::f64::{
    accepted, gradient_of, run_through_candidate, with_gradient,
};
use crate::correctness::cast_gradient_typed::tests::library;

/// A planted change of one gradient lane's (real, imaginary) F32 patterns.
type Fault = Box<dyn Fn([u32; 2]) -> [u32; 2]>;

/// The gradient bytes as (real, imaginary) F32 bit patterns.
fn pairs_of(bytes: &[u8]) -> Vec<[u32; 2]> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|lane| {
            [
                u32::from_le_bytes(lane[..4].try_into().unwrap()),
                u32::from_le_bytes(lane[4..].try_into().unwrap()),
            ]
        })
        .collect()
}

fn bytes_of(pairs: &[[u32; 2]]) -> Vec<u8> {
    pairs
        .iter()
        .flat_map(|pair| pair.iter().flat_map(|part| part.to_le_bytes()))
        .collect()
}

/// Flipping the lowest bit of any byte of any lane is rejected, except where the flip leaves a
/// NaN component a NaN (a payload is no part of the contract).
#[test]
fn a_c64_gradient_with_any_changed_component_is_rejected() {
    for stem in [
        "f32_exact_specials",
        "f64_exact_specials",
        "f16_exact_specials",
        "bf16_exact_specials",
        "c128_exact_vector",
        "c128_exact_rounded_components",
        "f16_exact_expanded",
        "f32_exact_slice",
    ] {
        let scenario = scenario_c64(stem);
        let outcome = library(scenario);
        assert!(accepted(scenario, &outcome), "{stem}");

        let grad = gradient_of(&outcome).clone();
        let lanes = pairs_of(grad.bytes());

        for (lane, pair) in lanes.iter().enumerate() {
            for byte in 0..8 {
                let mut bytes = grad.bytes().to_vec();
                bytes[lane * 8 + byte] ^= 1;

                let component = byte / 4;
                let flipped = u32::from_le_bytes(
                    bytes[lane * 8 + component * 4..lane * 8 + component * 4 + 4]
                        .try_into()
                        .unwrap(),
                );
                let both_nan =
                    f32::from_bits(pair[component]).is_nan() && f32::from_bits(flipped).is_nan();

                assert_eq!(
                    accepted(scenario, &with_gradient(&outcome, bytes)),
                    both_nan,
                    "{stem} lane {lane} byte {byte}"
                );
            }
        }
    }
}

#[test]
fn a_c64_gradient_with_a_wrong_projection_width_or_rounding_is_rejected() {
    // A real target's gradient has an imaginary component of positive zero: negative zero, a
    // nonzero value (the cotangent moved into it) or a copy of the real part is a fault.
    for stem in [
        "f32_exact_specials",
        "f64_exact_specials",
        "f16_exact_specials",
        "bf16_exact_specials",
        "f32_exact_vector",
        "f16_exact_transposed",
    ] {
        let scenario = scenario_c64(stem);
        let outcome = library(scenario);
        let lanes = pairs_of(gradient_of(&outcome).bytes());
        assert!(lanes.iter().all(|pair| pair[1] == 0), "{stem}");

        let faults: [(&str, Fault); 4] = [
            ("negative zero", Box::new(|[real, _]| [real, 0x8000_0000])),
            ("one", Box::new(|[real, _]| [real, 1.0f32.to_bits()])),
            ("copied real", Box::new(|[real, _]| [real, real])),
            ("moved", Box::new(|[real, _]| [0, real])),
        ];

        for (label, fault) in faults {
            let changed: Vec<[u32; 2]> = lanes.iter().map(|&pair| fault(pair)).collect();
            assert!(
                !accepted(scenario, &with_gradient(&outcome, bytes_of(&changed))),
                "{stem} {label}"
            );
        }

        // The gradient of an F32 leaf: the real components alone, four bytes per element.
        let narrow: Vec<u8> = lanes
            .iter()
            .flat_map(|pair| pair[0].to_le_bytes())
            .collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, narrow)),
            "{stem} real width"
        );
    }

    // A C128 gradient keeps the imaginary component: dropping it, swapping the components or
    // cutting each to half precision is a fault.
    let scenario = scenario_c64("c128_exact_vector");
    let outcome = library(scenario);
    let lanes = pairs_of(gradient_of(&outcome).bytes());
    assert!(lanes.iter().all(|pair| f32::from_bits(pair[1]) == 5.5));

    let faults: [(&str, Fault); 2] = [
        ("dropped", Box::new(|[real, _]| [real, 0])),
        ("swapped", Box::new(|[real, imaginary]| [imaginary, real])),
    ];

    for (label, fault) in faults {
        let changed: Vec<[u32; 2]> = lanes.iter().map(|&pair| fault(pair)).collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, bytes_of(&changed))),
            "c128 {label}"
        );
    }

    // Each component cut to binary16 precision moves the specials (1 + 3 * 2^-24 is not a half).
    let scenario = scenario_c64("c128_exact_specials");
    let outcome = library(scenario);
    let cut = |bits: u32| {
        BINARY16
            .decode(BINARY16.round(f64::from(f32::from_bits(bits))))
            .to_bits()
    };

    let halved: Vec<[u32; 2]> = pairs_of(gradient_of(&outcome).bytes())
        .iter()
        .map(|&[real, imaginary]| [cut(real), cut(imaginary)])
        .collect();

    assert!(!accepted(
        scenario,
        &with_gradient(&outcome, bytes_of(&halved))
    ));

    // The component-wise rounding is single: each lane of the rounding row equals Rust's own
    // `as f32` of each component.
    let rounding = scenario_c64("c128_exact_rounded_components");
    let outcome = library(rounding);
    let lanes = pairs_of(gradient_of(&outcome).bytes());
    let Some(Seed::C128(pairs)) = &rounding.seed else {
        panic!("a C128 seed");
    };

    for (lane, (pair, seed)) in lanes.iter().zip(pairs).enumerate() {
        for component in 0..2 {
            let want = seed[component] as f32;
            let got = f32::from_bits(pair[component]);
            if want.is_nan() {
                assert!(got.is_nan(), "lane {lane} component {component}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "lane {lane} component {component}"
                );
            }
        }
    }
}

/// The routed executor and the seeded wire through a real candidate worker process, on every
/// C64-source scenario.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn c64_cast_gradient_routing_runs_through_the_candidate_worker() {
    run_through_candidate(scenarios_c64());
}
