//! The planted faults only a complex F64 leaf can show on the C128-source table: an imaginary
//! part that is not positive zero on a real target's gradient, a dropped, swapped or
//! single-precision component, a gradient at the wrong width, a component compared as a word
//! (any NaN equals any NaN only per component), and the routing through a real candidate
//! worker.
use super::super::scenarios_c128::scenarios_c128;
use crate::correctness::cast_gradient_typed::tests::c128::scenario_c128;
use crate::correctness::cast_gradient_typed::tests::f64::{
    accepted, gradient_of, run_through_candidate, with_gradient,
};
use crate::correctness::cast_gradient_typed::tests::library;

/// A planted change of one gradient lane's (real, imaginary) F64 patterns.
type Fault = Box<dyn Fn([u64; 2]) -> [u64; 2]>;

/// The gradient bytes as (real, imaginary) F64 bit patterns.
fn pairs_of(bytes: &[u8]) -> Vec<[u64; 2]> {
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|lane| {
            [
                u64::from_le_bytes(lane[..8].try_into().unwrap()),
                u64::from_le_bytes(lane[8..].try_into().unwrap()),
            ]
        })
        .collect()
}

fn bytes_of(pairs: &[[u64; 2]]) -> Vec<u8> {
    pairs
        .iter()
        .flat_map(|pair| pair.iter().flat_map(|part| part.to_le_bytes()))
        .collect()
}

/// Flipping the lowest bit of any byte of any lane is rejected, except where the flip leaves a
/// NaN component a NaN (a payload is no part of the contract).
#[test]
fn a_c128_gradient_with_any_changed_component_is_rejected() {
    for stem in [
        "f32_exact_specials",
        "f64_exact_specials",
        "f16_exact_specials",
        "bf16_exact_specials",
        "c64_exact_specials",
        "c64_exact_widened_components",
        "f64_exact_exact_f64",
        "f16_exact_expanded",
        "f32_exact_slice",
    ] {
        let scenario = scenario_c128(stem);
        let outcome = library(scenario);
        assert!(accepted(scenario, &outcome), "{stem}");
        let grad = gradient_of(&outcome).clone();
        let lanes = pairs_of(grad.bytes());

        for (lane, pair) in lanes.iter().enumerate() {
            for byte in 0..16 {
                let mut bytes = grad.bytes().to_vec();
                bytes[lane * 16 + byte] ^= 1;
                let component = byte / 8;
                let at = lane * 16 + component * 8;
                let flipped = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
                let both_nan =
                    f64::from_bits(pair[component]).is_nan() && f64::from_bits(flipped).is_nan();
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
fn a_c128_gradient_with_a_wrong_projection_width_or_rounding_is_rejected() {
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
        let scenario = scenario_c128(stem);
        let outcome = library(scenario);
        let lanes = pairs_of(gradient_of(&outcome).bytes());
        assert!(lanes.iter().all(|pair| pair[1] == 0), "{stem}");

        let faults: [(&str, Fault); 4] = [
            (
                "negative zero",
                Box::new(|[real, _]| [real, 0x8000_0000_0000_0000]),
            ),
            ("one", Box::new(|[real, _]| [real, 1.0f64.to_bits()])),
            ("copied real", Box::new(|[real, _]| [real, real])),
            ("moved", Box::new(|[real, _]| [0, real])),
        ];

        for (label, fault) in faults {
            let changed: Vec<[u64; 2]> = lanes.iter().map(|&pair| fault(pair)).collect();
            assert!(
                !accepted(scenario, &with_gradient(&outcome, bytes_of(&changed))),
                "{stem} {label}"
            );
        }

        // The gradient of an F64 leaf: the real components alone, eight bytes per element.
        let narrow: Vec<u8> = lanes
            .iter()
            .flat_map(|pair| pair[0].to_le_bytes())
            .collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, narrow)),
            "{stem} real width"
        );

        // The gradient of a C64 leaf: each component cut to binary32, eight bytes per element.
        let single: Vec<u8> = lanes
            .iter()
            .flat_map(|pair| {
                pair.iter()
                    .flat_map(|&bits| (f64::from_bits(bits) as f32).to_le_bytes())
            })
            .collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, single)),
            "{stem} C64 width"
        );
    }

    // A C64 cotangent keeps its imaginary component beside the widened real one: dropping it,
    // swapping the components or cutting both to binary32 on the way back is a fault (the
    // specials hold F32 values, so the cut is exact there; the rounding fault is the F64 row).
    let scenario = scenario_c128("c64_exact_widened_components");
    let outcome = library(scenario);
    let lanes = pairs_of(gradient_of(&outcome).bytes());
    assert!(lanes.iter().any(|pair| pair[1] != 0));

    let faults: [(&str, Fault); 2] = [
        ("dropped", Box::new(|[real, _]| [real, 0])),
        ("swapped", Box::new(|[real, imaginary]| [imaginary, real])),
    ];

    for (label, fault) in faults {
        let changed: Vec<[u64; 2]> = lanes.iter().map(|&pair| fault(pair)).collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, bytes_of(&changed))),
            "c64 {label}"
        );
    }

    // An F64 cotangent returns exactly: each lane is rounded through binary32 in the fault, and
    // the specials hold values (1 + 2^-24, 1e300, subnormals) that step moves.
    let scenario = scenario_c128("f64_exact_exact_f64");
    let outcome = library(scenario);
    let rounded: Vec<[u64; 2]> = pairs_of(gradient_of(&outcome).bytes())
        .iter()
        .map(|&[real, imaginary]| [(f64::from_bits(real) as f32 as f64).to_bits(), imaginary])
        .collect();
    assert!(!accepted(
        scenario,
        &with_gradient(&outcome, bytes_of(&rounded))
    ));
}

/// The routed executor and the seeded wire through a real candidate worker process, on every
/// C128-source scenario.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn c128_cast_gradient_routing_runs_through_the_candidate_worker() {
    run_through_candidate(scenarios_c128());
}
