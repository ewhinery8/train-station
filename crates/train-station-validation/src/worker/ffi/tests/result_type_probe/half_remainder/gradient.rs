//! Direct native observations of the F16/BF16 floor `remainder` seeded VJP (recipe 120), before
//! any candidate pin. The derivative is `self: grad` and `other: -grad * self.div(other, "floor")`
//! (PyTorch v2.14.0 `derivatives.yaml`), so the expectation is the independent composition of
//! `half_floor_remainder::gradient`. Every requested-input subset runs with signed and nonfinite
//! seeds at one and four workers; an unrequested slot must be undefined and the caller's operand
//! bytes must survive. The forward result of each VJP run is the k02 native expectation except at
//! the named BF16 vector-lane NaN rows. Pre-existing accumulation has no native observation (the
//! native accumulating run mode is bound to the `div_trunc` recipe).

use std::mem::size_of;
use std::ptr;

use super::super::half_fmod::export;
use crate::correctness::half_floor_remainder::gradient::{GradientScenario, gradient_scenarios};
use crate::correctness::half_floor_remainder::matches;
use crate::correctness::half_fmod::{Cotangent, Vjp, matches_cotangent};
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, NativeCase, NativeContext, NativeResult,
    RunDescriptor,
};
use crate::worker::native::owned_literal_inputs;
use crate::worker::{EncodedTensor, RecipeId};

/// What one pass over the rows observed.
#[derive(Debug, PartialEq, Eq)]
struct Counts {
    /// Seeded VJP runs.
    runs: usize,
    /// Requested gradients compared with the native expectation.
    gradients: usize,
    /// Requested gradients whose row has no native quotient: only the independent value exists.
    independent_only: usize,
    /// Unrequested slots, each undefined.
    undefined: usize,
    /// Runs whose forward result is the named BF16 vector-lane NaN row, so it is not compared.
    forward_skipped: usize,
    /// Rows the native ABI cannot carry (I128/U128 operands).
    unobservable_rows: usize,
}

/// Prepares `row` with the operand slots in `tracked` requiring gradients, runs `body` on the case
/// and checks that the caller's operand bytes survive.
fn with_case<T>(
    context: &NativeContext,
    (row, tracked): (&GradientScenario, u8),
    body: impl FnOnce(&NativeCase) -> T,
) -> T {
    let owned = owned_literal_inputs(row.fixture(), tracked).unwrap();
    let before = owned._bytes.clone();
    let case = context
        .prepare(&CaseDescriptor {
            abi_version: ABI_VERSION,
            struct_size: size_of::<CaseDescriptor>() as u32,
            recipe_id: RecipeId::Remainder.as_u32(),
            input_count: owned.descriptors.len() as u32,
            inputs: owned.descriptors.as_ptr(),
            attributes: ptr::null(),
            attributes_bytes: 0,
        })
        .unwrap_or_else(|error| panic!("{} prepare: {error}", row.forward.name));

    let output = body(&case);
    assert_eq!(owned._bytes, before, "{} source state", row.forward.name);

    output
}

fn check_forward(row: &GradientScenario, result: &NativeResult) {
    let native = row.forward.native.as_ref().expect("a carried row");
    let (dtype, actual) = export(result, 0).expect("the result is defined");

    assert!(
        matches(native, row.forward.half, dtype, &actual),
        "{} forward: native {dtype} {:?} expected {:?}",
        row.forward.name,
        actual.bytes(),
        native.bytes()
    );
}

/// Compares one gradient with its native expectation; `false` when only the independent value
/// exists (no native quotient).
fn check_gradient(
    (row, vjp, slot): (&GradientScenario, &Vjp, usize),
    cotangent: &Cotangent,
    (dtype, actual): (&str, &EncodedTensor),
) -> bool {
    let Some(native) = &cotangent.native else {
        return false;
    };

    let expectation = Cotangent {
        dtype: cotangent.dtype,
        expected: native.clone(),
        native: None,
    };

    assert!(
        matches_cotangent(&expectation, dtype, actual),
        "{} {} slot {slot}: native {dtype} {:?} expected {:?} independent {:?} seed {:?}",
        row.forward.name,
        vjp.seed_name,
        actual.bytes(),
        native.bytes(),
        cotangent.expected.bytes(),
        vjp.seed.bytes()
    );

    true
}

fn observe_vjp(
    context: &NativeContext,
    (row, vjp): (&GradientScenario, &Vjp),
    counts: &mut Counts,
) {
    let slots = row.gradient_slots();
    let seed = owned_literal_inputs(&vjp.seed_fixture(row.forward.half), 0).unwrap();

    for tracked in (1..=slots).filter(|mask| mask & !slots == 0) {
        with_case(context, (row, tracked), |case| {
            let result = case
                .run(&RunDescriptor::vjp(seed.descriptors.as_ptr(), 1))
                .unwrap_or_else(|error| {
                    panic!("{} {} vjp: {error}", row.forward.name, vjp.seed_name)
                });
            counts.runs += 1;

            if row.forward.wide_quotient {
                counts.forward_skipped += 1;
            } else {
                check_forward(row, &result);
            }

            for (slot, cotangent) in [&vjp.dividend, &vjp.divisor].into_iter().enumerate() {
                let observed = export(&result, slot as u32 + 1);
                if tracked & (1 << slot) == 0 {
                    assert!(
                        observed.is_none(),
                        "{} slot {slot} is untracked",
                        row.forward.name
                    );
                    counts.undefined += 1;
                    continue;
                }

                let cotangent = cotangent.as_ref().expect("a tracked slot is floating");
                let (dtype, actual) =
                    observed.unwrap_or_else(|| panic!("{} slot {slot} gradient", row.forward.name));

                if check_gradient((row, vjp, slot), cotangent, (dtype, &actual)) {
                    counts.gradients += 1;
                } else {
                    counts.independent_only += 1;
                }
            }
        });
    }
}

#[allow(clippy::print_stdout)]
fn observe(rows: &[GradientScenario], workers: u32) -> Counts {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
    let mut counts = Counts {
        runs: 0,
        gradients: 0,
        independent_only: 0,
        undefined: 0,
        forward_skipped: 0,
        unobservable_rows: 0,
    };

    for row in rows {
        // The native ABI has no I128/U128 scalar type: those rows keep the independent state.
        if row
            .fixture()
            .bases()
            .iter()
            .any(|base| matches!(base.dtype(), "i128" | "u128"))
        {
            counts.unobservable_rows += 1;
            continue;
        }

        for vjp in &row.vjps {
            observe_vjp(&context, (row, vjp), &mut counts);
        }
    }
    println!("half remainder gradient native workers={workers}: {counts:?}");

    counts
}

/// Every requested gradient of every carried row equals its native expectation (the independent
/// composition over the native quotient) at one and four workers, with identical counts.
#[test]
#[allow(clippy::print_stdout)]
fn half_remainder_native_seeded_vjp_observations() {
    let rows = gradient_scenarios();
    let counts: Vec<_> = [1, 4].map(|workers| observe(&rows, workers)).into();
    println!("half remainder gradient native: rows={}", rows.len());

    assert_eq!(counts[0], counts[1]);
    assert_eq!(counts[0], EXPECTED);
}

/// 1,260 seeded VJP runs (374 rows, 36 of which carry I128/U128 operands that the native ABI
/// cannot carry and keep the independent state), 1,552 requested gradients equal to the native
/// expectation, 968 unrequested slots undefined and 72 runs on the BF16 vector-lane NaN rows whose
/// forward result is not compared; no gradient is independent-only.
const EXPECTED: Counts = Counts {
    runs: 1260,
    gradients: 1552,
    independent_only: 0,
    undefined: 968,
    forward_skipped: 72,
    unobservable_rows: 36,
};
