//! The planted faults only a BF16 leaf can show (a gradient kept at F32 width or cut to binary16
//! width, an F32 intermediate step, a dropped real projection) and the routing through a real
//! candidate worker process.
use super::super::Seed;
use super::super::oracle::{BFLOAT16, BINARY16};
use super::super::scenarios_bf16::scenarios_bf16;
use crate::correctness::cast_gradient_typed::tests::bf16::scenario_bf16;
use crate::correctness::cast_gradient_typed::tests::f64::{
    accepted, gradient_of, run_through_candidate, with_gradient,
};
use crate::correctness::cast_gradient_typed::tests::library;

#[test]
fn a_bf16_gradient_with_a_wrong_width_step_or_projection_is_rejected() {
    for stem in [
        "f32_exact_specials",
        "f64_exact_specials",
        "f16_exact_specials",
        "c64_exact_specials",
        "c128_exact_specials",
        "c128_exact_double_rounding",
        "f16_exact_expanded",
    ] {
        let scenario = scenario_bf16(stem);
        let outcome = library(scenario);
        assert!(accepted(scenario, &outcome), "{stem}");
        let grad = gradient_of(&outcome).clone();

        for lane in 0..grad.bytes().len() / 2 {
            let mut bytes = grad.bytes().to_vec();
            bytes[lane * 2] ^= 1;
            let word = u16::from_le_bytes([grad.bytes()[lane * 2], grad.bytes()[lane * 2 + 1]]);
            let lane_is_nan = word & 0x7fff > 0x7f80;
            // Any NaN equals any NaN: flipping a payload bit of a NaN lane is no fault.
            assert_eq!(
                accepted(scenario, &with_gradient(&outcome, bytes)),
                lane_is_nan,
                "{stem} lane {lane}"
            );
        }

        let lanes: Vec<u16> = grad
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|lane| u16::from_le_bytes(*lane))
            .collect();

        // The gradient kept at the cast-back dtype's F32 width.
        let widened: Vec<u8> = lanes
            .iter()
            .flat_map(|&lane| BFLOAT16.decode(lane).to_le_bytes())
            .collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, widened)),
            "{stem} f32 width"
        );

        // The gradient of a binary16 leaf: the same values cut to binary16 width.
        let narrowed: Vec<u8> = lanes
            .iter()
            .flat_map(|&lane| {
                BINARY16
                    .round(f64::from(BFLOAT16.decode(lane)))
                    .to_le_bytes()
            })
            .collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, narrowed)),
            "{stem} f16 width"
        );
    }

    // An F32 intermediate step: the wide cotangent narrows to F32, then to bfloat16.
    for stem in ["f64_exact_double_rounding", "c128_exact_double_rounding"] {
        let scenario = scenario_bf16(stem);
        let outcome = library(scenario);
        let double: Vec<u8> = match scenario.seed.as_ref().unwrap() {
            Seed::F64(values) => values.iter().map(|&value| value as f32).collect::<Vec<_>>(),
            Seed::C128(pairs) => pairs.iter().map(|&[real, _]| real as f32).collect(),
            _ => panic!("a wide seed"),
        }
        .iter()
        .flat_map(|&value| BFLOAT16.round(f64::from(value)).to_le_bytes())
        .collect();

        let single = gradient_of(&outcome).bytes();
        assert_ne!(double, single, "{stem}");

        // Every one of the four wide values is moved by the F32 step.
        for (lane, (one, two)) in single.chunks(2).zip(double.chunks(2)).enumerate() {
            assert_ne!(one, two, "{stem} lane {lane}");
        }

        assert!(
            !accepted(scenario, &with_gradient(&outcome, double)),
            "{stem}"
        );

        // The two-step answer is exactly what the table derives for LibTorch.
        assert!(scenario.narrowed_through_f32().is_some(), "{stem}");
    }

    // A dropped real projection returns the imaginary component (5.5).
    let imaginary_word = BFLOAT16.encode_exact(5.5).to_le_bytes();
    for stem in ["c64_exact_vector", "c128_exact_vector"] {
        let scenario = scenario_bf16(stem);
        let outcome = library(scenario);
        let lanes = gradient_of(&outcome).bytes().len() / 2;
        let imaginary: Vec<u8> = (0..lanes).flat_map(|_| imaginary_word).collect();
        assert!(
            !accepted(scenario, &with_gradient(&outcome, imaginary)),
            "{stem}"
        );
    }
}

/// The routed executor and the seeded wire through a real candidate worker process, on every
/// BF16-source scenario.
#[test]
#[ignore = "requires a built train-station-candidate beside the test executable"]
fn bf16_cast_gradient_routing_runs_through_the_candidate_worker() {
    run_through_candidate(scenarios_bf16());
}
