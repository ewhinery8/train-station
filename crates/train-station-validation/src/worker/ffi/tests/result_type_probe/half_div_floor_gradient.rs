//! Direct native observations of the F16/BF16 `div_floor` seeded VJP (recipe 121), before any
//! candidate pin. The independent expectation is a present zero of each requested floating
//! operand's own dtype and shape and an undefined unrequested slot. The native accumulating run
//! mode is bound to the `div_trunc` recipe, so pre-existing accumulation has no native observation
//! here; the pin in f04 and the independent expectation own it.

use super::half_quotient::{check_gradient_slots, with_gradient_case};
use crate::correctness::half_div_floor::gradient::gradient_scenarios;
use crate::correctness::half_div_floor::matches;
use crate::correctness::half_quotient::GradientScenario;
use crate::worker::RecipeId;
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext, NativeResult, RunDescriptor};
use crate::worker::native::owned_literal_inputs;

/// Functional VJP runs, present gradients, undefined unrequested slots and independent-only rows
/// per worker budget.
const EXPECTED_COUNTS: [usize; 4] = [1776, 1416, 2136, 36];

fn check_forward(row: &GradientScenario, result: &NativeResult) {
    let (dtype, actual) = super::div_floor::export(result, 0).expect("defined result");

    assert!(
        matches(row.native().unwrap(), row.dtype(), dtype, &actual),
        "{} native forward",
        row.name()
    );
}

/// Both worker budgets observe every requested-input subset with signed and nonfinite seeds; the
/// forward result of each VJP run equals the f02 native expectation and the caller's input bytes
/// are unchanged.
#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_gradient_native_present_zero_observations() {
    let rows = gradient_scenarios();
    let mut all_counts = Vec::new();
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        let mut counts = [0usize; 4];
        for row in &rows {
            if row.native().is_none() {
                counts[3] += 1;
                continue;
            }

            for vjp in row.vjps() {
                let seed = owned_literal_inputs(&vjp.seed_fixture(row.dtype()), 0).unwrap();
                for tracked in (0..=3).filter(|tracked| tracked & !row.gradient_slots() == 0) {
                    with_gradient_case(&context, (row, tracked, RecipeId::DivFloor), |case| {
                        let result = case
                            .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                            .unwrap_or_else(|error| {
                                panic!("{} VJP tracked={tracked}: {error}", row.name())
                            });
                        check_forward(row, &result);

                        let (present, undefined) =
                            check_gradient_slots(&result, (row, vjp), (tracked, false));
                        counts[0] += 1;
                        counts[1] += present;
                        counts[2] += undefined;
                    });
                }
            }
        }

        println!(
            "half div_floor gradient native workers={workers} runs,present,undefined,independent-only={counts:?}"
        );
        all_counts.push(counts);
    }

    assert_eq!(all_counts[0], all_counts[1]);
    assert_eq!(all_counts[0], EXPECTED_COUNTS);
}
