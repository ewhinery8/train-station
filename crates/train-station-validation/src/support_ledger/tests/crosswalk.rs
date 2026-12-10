//! Static proof that a composition row names the primitives its example consumer calls.
//!
//! The crosswalk is hand-written, so it can drift from the code it describes. Each entry here
//! reads the consumer's source and requires every call the row relies on to appear in it, the
//! row to name that operation, and the row's needs to include the dtype the call receives.
//! Nothing is executed: a ledger cell is the evidence that an operation works, this test only
//! proves that the row asks for the right cells.

use super::super::workspace_root;
use crate::support_ledger::grid::Mode;
use crate::support_ledger::spec::{
    BOOL_ONLY, COMPOSITION_ROWS, CompositionRow, F32_ONLY, Need, Primitive, need, op,
};

/// One call in a consumer's source and the cell it needs: the receiving operand's dtype.
struct Call {
    pattern: &'static str,
    primitive: &'static str,
    input_dtype: &'static str,
}

const fn call(pattern: &'static str, primitive: &'static str, input_dtype: &'static str) -> Call {
    Call {
        pattern,
        primitive,
        input_dtype,
    }
}

const DROPOUT_SOURCE: &str = "crates/train-station-examples/src/layers/dropout.rs";
const LOOP_POLICY_SOURCE: &str = "crates/train-station-examples/src/support/loop_policies.rs";

/// `Dropout::forward` draws uniforms, compares with `ge`, casts the Bool mask to F32, divides by
/// the keep probability and multiplies the input.
const DROPOUT_CALLS: &[Call] = &[
    call("Tensor::uniform(", "uniform", "f32"),
    call(".ge(", "ge", "f32"),
    call(".cast(", "cast", "bool"),
    call(".div(", "div", "f32"),
    call(".mul(", "mul", "f32"),
];

/// `all_finite` in the loop policy (the consumer of `gradients_finite`) reduces the Bool `isfinite` result with
/// `all` and joins several tensors with `logical_and`, both on Bool.
const FINITE_CALLS: &[Call] = &[
    call(".isfinite()", "isfinite", "f32"),
    call(".all(", "all", "bool"),
    call(".logical_and(", "logical_and", "bool"),
];

fn read_source(path: &str) -> String {
    std::fs::read_to_string(workspace_root().join(path)).expect("consumer source")
}

fn row_number(number: u8) -> &'static CompositionRow {
    COMPOSITION_ROWS
        .iter()
        .find(|row| row.number == number)
        .expect("composition row")
}

fn row_with(row: &CompositionRow, primitives: Vec<Primitive>) -> CompositionRow {
    CompositionRow {
        primitives: Box::leak(primitives.into_boxed_slice()),
        ..*row
    }
}

/// Every way the row's crosswalk disagrees with the source: a call that is not in the source,
/// an operation the row does not name, or a dtype the row does not need.
fn crosswalk_faults(row: &CompositionRow, source: &str, calls: &[Call]) -> Vec<String> {
    let mut faults = Vec::new();

    for call in calls {
        if !source.contains(call.pattern) {
            faults.push(format!("stale call {}", call.pattern));
        }

        let Some(primitive) = row
            .primitives
            .iter()
            .find(|primitive| primitive.name == call.primitive)
        else {
            faults.push(format!("missing primitive {}", call.primitive));
            continue;
        };

        let required = Need {
            dtype: call.input_dtype,
            mode: Mode::Forward,
        };
        if !primitive.needs.contains(&required) {
            faults.push(format!(
                "missing domain {} {}",
                call.primitive, call.input_dtype
            ));
        }
    }

    faults
}

#[test]
fn dropout_row_names_the_primitives_the_block_calls() {
    let source = read_source(DROPOUT_SOURCE);
    let dropout = row_number(8);

    assert_eq!(
        crosswalk_faults(dropout, &source, DROPOUT_CALLS),
        Vec::<String>::new()
    );
    assert!(
        !source.contains(".lt("),
        "the mask comparison is ge; a later change to lt needs the row updated"
    );
    assert!(
        dropout
            .primitives
            .iter()
            .all(|primitive| primitive.name != "lt")
    );

    // Planted faults: the old `lt` crosswalk, a Bool mask cast with no Bool need, and a source
    // that no longer calls `ge`.
    let without_ge: Vec<Primitive> = dropout
        .primitives
        .iter()
        .map(|primitive| {
            if primitive.name == "ge" {
                op("lt", primitive.needs)
            } else {
                *primitive
            }
        })
        .collect();
    assert_eq!(
        crosswalk_faults(&row_with(dropout, without_ge), &source, DROPOUT_CALLS),
        ["missing primitive ge"]
    );

    let float_cast: Vec<Primitive> = dropout
        .primitives
        .iter()
        .map(|primitive| {
            if primitive.name == "cast" {
                op("cast", F32_ONLY)
            } else {
                *primitive
            }
        })
        .collect();
    assert_eq!(
        crosswalk_faults(&row_with(dropout, float_cast), &source, DROPOUT_CALLS),
        ["missing domain cast bool"]
    );

    assert_eq!(
        crosswalk_faults(dropout, &source.replace(".ge(", ".lt("), DROPOUT_CALLS),
        ["stale call .ge("]
    );
}

#[test]
fn training_loop_row_names_the_bool_reduction_the_finite_check_calls() {
    let source = read_source(LOOP_POLICY_SOURCE);
    let training_loop = row_number(13);

    assert_eq!(
        crosswalk_faults(training_loop, &source, FINITE_CALLS),
        Vec::<String>::new()
    );

    // `gradients_finite` is the loop policy's entry and delegates to the private `all_finite`
    // that holds the Tensor-side reduction and its single Bool read.
    assert!(source.contains("fn all_finite(tensors: &[&Tensor])"));
    assert!(source.contains("all_finite(&present)"));
    assert!(source.contains("to_vec::<Bool>()"));

    // Planted faults: `all` needed only on F32 (what the consumer never reduces), the Bool
    // join missing, and a source that no longer reduces with `all`.
    let float_all: Vec<Primitive> = training_loop
        .primitives
        .iter()
        .map(|primitive| {
            if primitive.name == "all" {
                op("all", F32_ONLY)
            } else {
                *primitive
            }
        })
        .collect();
    assert_eq!(
        crosswalk_faults(&row_with(training_loop, float_all), &source, FINITE_CALLS),
        ["missing domain all bool"]
    );

    let without_join: Vec<Primitive> = training_loop
        .primitives
        .iter()
        .filter(|primitive| primitive.name != "logical_and")
        .copied()
        .collect();
    assert_eq!(
        crosswalk_faults(
            &row_with(training_loop, without_join),
            &source,
            FINITE_CALLS
        ),
        ["missing primitive logical_and"]
    );

    assert_eq!(
        crosswalk_faults(
            training_loop,
            &source.replace(".all(", ".any("),
            FINITE_CALLS
        ),
        ["stale call .all("]
    );

    // The real requirement keeps the Bool all: a Bool forward need, no more and no less.
    let all = training_loop
        .primitives
        .iter()
        .find(|primitive| primitive.name == "all")
        .expect("all");
    assert_eq!(all.needs, BOOL_ONLY);
    assert_eq!(all.needs, [need("bool", Mode::Forward)]);
}

#[test]
fn every_composition_row_survives_the_crosswalk_correction() {
    assert_eq!(COMPOSITION_ROWS.len(), 17);

    for (index, row) in COMPOSITION_ROWS.iter().enumerate() {
        assert_eq!(usize::from(row.number), index + 1);
    }
}
