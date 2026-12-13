//! The independent half `div_floor` oracle against native ATen: every f01 observation element
//! and every fixture with a native expectation, under both worker budgets. A native disagreement
//! fails the test; an exception must be named here.

use std::{mem::size_of, ptr};

use super::half_div_floor::{Class, observations};
use super::half_div_floor_hypotheses::FORMATS;
use crate::correctness::half_div_floor::{element, matches, scenarios};
use crate::correctness::half_quotient::Rounding;
use crate::worker::RecipeId;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, NativeContext, RunDescriptor,
};
use crate::worker::native::owned_literal_inputs;

/// Native elements of the f01 rows per worker budget, whose bits the oracle must reproduce.
const OBSERVED_ELEMENTS: usize = 19_052;

/// Fixtures with a native expectation (the rest are independent-only: I128/U128 and zero-stride
/// divisor views) and the independent-only count.
const FIXTURES: (usize, usize) = (324, 42);

/// The oracle reproduces every element of the f01 observation table, in both lanes and both
/// divisor classes, so no native-only exception exists in it.
#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_oracle_reproduces_every_f01_observation() {
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        let mut elements = 0;
        for format in FORMATS {
            for row in observations(&context, format) {
                let rounding = match row.class {
                    Class::General => Rounding::General,
                    Class::SingleElement => Rounding::SingleElement,
                };

                for index in 0..row.native.len() {
                    let divisor = match row.class {
                        Class::General => row.converted_divisors[index],
                        Class::SingleElement => row.original_divisors[index],
                    };
                    let bits = element(
                        rounding,
                        format.name,
                        f64::from(row.dividends[index]),
                        f64::from(divisor),
                    );

                    assert!(
                        row.same(bits, row.native[index]),
                        "{} {:?} {} / {divisor}: oracle {bits:#06x} native {:#06x}",
                        format.name,
                        row.class,
                        row.dividends[index],
                        row.native[index]
                    );
                    elements += 1;
                }
            }
        }

        println!("half div_floor oracle workers={workers}: f01 elements reproduced={elements}");
        assert_eq!(elements, OBSERVED_ELEMENTS);
    }
}

/// Every fixture with a native expectation runs natively at both budgets and matches the oracle's
/// native-conversion result; caller input bytes stay unchanged.
#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_oracle_matches_native_on_every_fixture() {
    let rows = scenarios();
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        let (mut observed, mut independent_only) = (0, 0);

        for row in &rows {
            let Some(native) = &row.native else {
                independent_only += 1;
                continue;
            };

            let owned = owned_literal_inputs(&row.fixture, 0).unwrap();
            let before = owned._bytes.clone();
            let case = context
                .prepare(&CaseDescriptor {
                    abi_version: ABI_VERSION,
                    struct_size: size_of::<CaseDescriptor>() as u32,
                    recipe_id: RecipeId::DivFloor.as_u32(),
                    input_count: owned.descriptors.len() as u32,
                    inputs: owned.descriptors.as_ptr(),
                    attributes: ptr::null(),
                    attributes_bytes: 0,
                })
                .unwrap_or_else(|error| panic!("{} prepare: {error}", row.name));
            let result = case
                .run(&RunDescriptor::forward())
                .unwrap_or_else(|error| panic!("{} run: {error}", row.name));
            let (dtype, actual) = super::div_floor::export(&result, 0).expect("defined result");
            assert!(
                matches(native, row.half, dtype, &actual),
                "{} ({:?}): native {dtype} {:?} oracle {:?}",
                row.name,
                row.rounding,
                actual.bytes(),
                native.bytes()
            );

            assert_eq!(owned._bytes, before, "{} source state", row.name);
            observed += 1;
        }

        println!(
            "half div_floor oracle workers={workers}: fixtures={observed} independent_only={independent_only}"
        );
        assert_eq!((observed, independent_only), FIXTURES);
    }
}
