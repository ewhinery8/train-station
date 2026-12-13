//! Native observation of the mixed half/wider-float `div_floor` rows (recipe 121): the result
//! dtype of the pinned `result_type` and the F32/F64 floor quotient of the exactly converted
//! operands, at both worker budgets. A native difference would be its own named row.

use std::{mem::size_of, ptr};

use crate::correctness::floor_remainder::matches;
use crate::correctness::half_div_floor::mixed::scenarios;
use crate::worker::RecipeId;
use crate::worker::ffi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, NativeContext, RunDescriptor,
};
use crate::worker::native::owned_literal_inputs;

/// Rows per worker budget and the promoted dtype counts (F32, F64).
const ROWS: (usize, usize, usize) = (38, 24, 14);

#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_mixed_rows_match_native_result_type_and_values() {
    let rows = scenarios();
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();
        let (mut observed, mut f32_rows, mut f64_rows) = (0, 0, 0);
        for row in &rows {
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
                matches(&row.expected, (row.result, dtype), &actual),
                "{}: native {dtype} {:?} independent {} {:?}",
                row.name,
                actual.bytes(),
                row.result,
                row.expected.bytes()
            );
            assert_eq!(owned._bytes, before, "{} source state", row.name);
            observed += 1;
            if row.result == "f32" {
                f32_rows += 1;
            } else {
                f64_rows += 1;
            }
        }
        println!(
            "half div_floor mixed native workers={workers}: rows={observed} f32={f32_rows} f64={f64_rows}"
        );
        assert_eq!((observed, f32_rows, f64_rows), ROWS);
    }
}
