//! Structural, indexing, construction, cast and copy acceptance on 15 dtypes (I128 and U128 have
//! no LibTorch scalar type). Typed constructors probe all 15 dtypes, including native answers
//! outside the candidate's current output domain.
//! Gather and index-select observe I32/I64 indices over every value dtype;
//! the indexing operations also observe every index dtype over F32 values.

use super::{Backward, Operand, Probe, observe_all};
use crate::contract::libtorch_gaps::{LIBTORCH_GAPS, libtorch_answers};
use crate::contract::libtorch_refusals::{
    STRUCTURAL_REFUSALS, can_require_grad, output_has_gradient,
};
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::code_of;

const MATRIX: &[i64] = &[2, 3];
const VECTOR: &[i64] = &[3];
const ROWS: &[i64] = &[2];

/// Every dtype LibTorch has a scalar type for. `arange` includes the pairs ATen refuses.
const VALUE_DTYPES: &[&str] = &[
    "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f16", "bf16", "f32", "f64",
    "c64", "c128",
];

/// Every dtype the probes name as a cast target, with the operation name the table uses.
const CAST_TARGETS: &[(&str, &str)] = &[
    ("cast_to_bool", "bool"),
    ("cast_to_i8", "i8"),
    ("cast_to_u8", "u8"),
    ("cast_to_i16", "i16"),
    ("cast_to_u16", "u16"),
    ("cast_to_i32", "i32"),
    ("cast_to_u32", "u32"),
    ("cast_to_i64", "i64"),
    ("cast_to_u64", "u64"),
    ("cast_to_f16", "f16"),
    ("cast_to_bf16", "bf16"),
    ("cast_to_f32", "f32"),
    ("cast_to_f64", "f64"),
    ("cast_to_c64", "c64"),
    ("cast_to_c128", "c128"),
];

fn words(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// One `u32` word per value: the view-probe wire.
fn view_words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// A basic-index block selecting position `1` of axis 0: the count and one 32-byte record.
fn index_attributes() -> Vec<u8> {
    words(&[1, 0, 1, 0, 0])
}

/// The typed-arange wire with signed bounds and an explicit output dtype.
fn arange_attributes(dtype: &str) -> Vec<u8> {
    let mut bytes = view_words(&[1, code_of("i64"), code_of(dtype), 0]);
    for value in [0i128, 3, 1] {
        bytes.extend(value.to_le_bytes());
    }
    bytes
}

/// The six-word construction wire: count, two seed words and three operation words.
fn construction_attributes(count: u64, operation: [u64; 3]) -> Vec<u8> {
    let mut bytes = count.to_le_bytes().to_vec();

    for word in [0, 0].into_iter().chain(operation) {
        bytes.extend(u64::to_le_bytes(word));
    }

    bytes
}

fn real_construction_attributes(dtype: &str) -> Vec<u8> {
    let code = if dtype == "f32" { 0 } else { code_of(dtype) };
    construction_attributes(4, [0, float_word(1.0), u64::from(code)])
}

/// The `randint` wire for four elements with bounds that fit the output dtype.
fn randint_attributes(dtype: &str) -> Vec<u8> {
    let code = if dtype == "i64" { 0 } else { code_of(dtype) };
    let upper = if dtype == "bool" { 2 } else { 4 };
    construction_attributes(4, [0, upper, u64::from(code)])
}

/// The `randperm` wire for four elements; word 5 names the output dtype and zero keeps I64.
fn randperm_attributes(dtype: &str) -> Vec<u8> {
    let code = if dtype == "i64" { 0 } else { code_of(dtype) };
    construction_attributes(4, [0, 0, u64::from(code)])
}

/// The typed constant wire: count, destination dtype, specimen and reserved zero words.
fn allocation_attributes(dtype: &str) -> Vec<u8> {
    crate::contract::ConstructionWords([3, u64::from(code_of(dtype)), 0, 0, 0, 0]).encode()
}

fn constant_attributes(dtype: &str) -> Vec<u8> {
    words(&[17, i64::from(code_of(dtype)), 0, 0, 0, 0])
}

fn float_word(value: f32) -> u64 {
    u64::from(value.to_bits())
}

fn cast_probe(name: &'static str, target: &str) -> Probe {
    let mut attributes = code_of(target).to_le_bytes().to_vec();
    attributes.extend(1u32.to_le_bytes());
    Probe::new(name, RecipeId::Cast, vec![Operand::Like(MATRIX)]).attributes(&attributes)
}

fn probes() -> Vec<Probe> {
    let one = 1.0f32.to_le_bytes();
    let mut probes = vec![
        Probe::new(
            "copy",
            RecipeId::Copy,
            vec![Operand::Like(MATRIX), Operand::Like(MATRIX)],
        ),
        Probe::new(
            "concatenate",
            RecipeId::Concatenate,
            vec![Operand::Like(MATRIX), Operand::Like(MATRIX)],
        )
        .attributes(&words(&[0])),
        Probe::new(
            "stack",
            RecipeId::Stack,
            vec![Operand::Like(MATRIX), Operand::Like(MATRIX)],
        )
        .attributes(&words(&[0])),
        Probe::new("compact", RecipeId::Compact, vec![Operand::Like(MATRIX)]),
        Probe::new("slice", RecipeId::ViewProbe, vec![Operand::Like(MATRIX)])
            .attributes(&view_words(&[2, 0, 0, 1])),
        Probe::new("select", RecipeId::Select, vec![Operand::Like(MATRIX)])
            .attributes(&words(&[0, 1])),
        Probe::new("index", RecipeId::Index, vec![Operand::Like(MATRIX)])
            .attributes(&index_attributes()),
        Probe::new(
            "set_index",
            RecipeId::SetIndex,
            vec![Operand::Like(MATRIX), Operand::Like(VECTOR)],
        )
        .attributes(&index_attributes()),
        Probe::new("unfold", RecipeId::Unfold, vec![Operand::Like(MATRIX)])
            .attributes(&words(&[1, 2, 1])),
        Probe::new(
            "gather",
            RecipeId::Gather,
            vec![Operand::Like(MATRIX), Operand::Fixed("i64", MATRIX)],
        )
        .attributes(&words(&[1])),
        Probe::new(
            "index_select",
            RecipeId::IndexSelect,
            vec![Operand::Like(MATRIX), Operand::Fixed("i64", ROWS)],
        )
        .attributes(&words(&[0])),
        Probe::new(
            "scatter",
            RecipeId::Scatter,
            vec![
                Operand::Like(MATRIX),
                Operand::Fixed("i64", MATRIX),
                Operand::Like(MATRIX),
            ],
        )
        .attributes(&words(&[1])),
        Probe::new(
            "scatter_add",
            RecipeId::ScatterAdd,
            vec![
                Operand::Like(MATRIX),
                Operand::Fixed("i64", MATRIX),
                Operand::Like(MATRIX),
            ],
        )
        .attributes(&words(&[1])),
        Probe::new(
            "masked_fill",
            RecipeId::MaskedFill,
            vec![Operand::Like(MATRIX), Operand::Fixed("bool", MATRIX)],
        )
        .attributes(&one),
        Probe::new(
            "masked_select",
            RecipeId::MaskedSelect,
            vec![Operand::Like(MATRIX), Operand::Fixed("bool", MATRIX)],
        ),
        Probe::new(
            "masked_scatter",
            RecipeId::MaskedScatter,
            vec![
                Operand::Like(MATRIX),
                Operand::Fixed("bool", MATRIX),
                Operand::Like(MATRIX),
            ],
        ),
        Probe::new(
            "where_cond",
            RecipeId::WhereCond,
            vec![
                Operand::Like(MATRIX),
                Operand::Fixed("bool", MATRIX),
                Operand::Like(MATRIX),
            ],
        ),
        Probe::new("fill", RecipeId::Fill, vec![Operand::Like(MATRIX)]).attributes(&one),
        Probe::new("empty", RecipeId::Empty, Vec::new()).attributes_for(allocation_attributes),
        Probe::new(
            "empty_like",
            RecipeId::EmptyLike,
            vec![Operand::Like(&[17])],
        )
        .attributes_for(allocation_attributes),
        Probe::new(
            "zeros_like",
            RecipeId::ZerosLike,
            vec![Operand::Like(&[17])],
        )
        .attributes_for(allocation_attributes),
        Probe::new("ones_like", RecipeId::OnesLike, vec![Operand::Like(&[17])])
            .attributes_for(allocation_attributes),
        Probe::new("full_like", RecipeId::FullLike, vec![Operand::Like(&[17])])
            .attributes_for(allocation_attributes),
        Probe::new("ones", RecipeId::Ones, Vec::new()).attributes_for(constant_attributes),
        Probe::new("full", RecipeId::Full, Vec::new()).attributes_for(constant_attributes),
        Probe::new("arange", RecipeId::Arange, Vec::new())
            .on(VALUE_DTYPES)
            .attributes_for(arange_attributes),
        Probe::new("linspace", RecipeId::Linspace, Vec::new())
            .on(VALUE_DTYPES)
            .attributes_for(real_construction_attributes),
        Probe::new("uniform", RecipeId::Uniform, Vec::new())
            .on(VALUE_DTYPES)
            .attributes_for(real_construction_attributes),
        Probe::new("normal", RecipeId::Normal, Vec::new())
            .on(VALUE_DTYPES)
            .attributes_for(real_construction_attributes),
        Probe::new("randint", RecipeId::Randint, Vec::new())
            .on(VALUE_DTYPES)
            .attributes_for(randint_attributes),
        Probe::new("randperm", RecipeId::Randperm, Vec::new())
            .on(VALUE_DTYPES)
            .attributes_for(randperm_attributes),
    ];

    probes.extend([
        Probe::new(
            "gather",
            RecipeId::Gather,
            vec![Operand::Like(MATRIX), Operand::Fixed("i32", MATRIX)],
        )
        .attributes(&words(&[1])),
        Probe::new(
            "index_select",
            RecipeId::IndexSelect,
            vec![Operand::Like(MATRIX), Operand::Fixed("i32", ROWS)],
        )
        .attributes(&words(&[0])),
    ]);

    // The index operand takes every dtype in turn over an F32 value operand.
    let indexed = |name, recipe, operands: Vec<Operand>, attributes: &[u8]| {
        Probe::new(name, recipe, operands).attributes(attributes)
    };

    probes.extend([
        indexed(
            "gather_index_dtype",
            RecipeId::Gather,
            vec![Operand::Fixed("f32", MATRIX), Operand::Selector(MATRIX)],
            &words(&[1]),
        ),
        indexed(
            "index_select_index_dtype",
            RecipeId::IndexSelect,
            vec![Operand::Fixed("f32", MATRIX), Operand::Selector(ROWS)],
            &words(&[0]),
        ),
        indexed(
            "scatter_index_dtype",
            RecipeId::Scatter,
            vec![
                Operand::Fixed("f32", MATRIX),
                Operand::Selector(MATRIX),
                Operand::Fixed("f32", MATRIX),
            ],
            &words(&[1]),
        ),
        indexed(
            "scatter_add_index_dtype",
            RecipeId::ScatterAdd,
            vec![
                Operand::Fixed("f32", MATRIX),
                Operand::Selector(MATRIX),
                Operand::Fixed("f32", MATRIX),
            ],
            &words(&[1]),
        ),
    ]);

    probes.extend(
        CAST_TARGETS
            .iter()
            .map(|&(name, target)| cast_probe(name, target)),
    );

    probes
}

/// Whether a seeded backward pass is refused by rule for `operation` on `dtype`: PyTorch lets only
/// a float or complex tensor require a gradient. The `_index_dtype` probes track an F32 value, so their
/// backward pass does not depend on the probed index dtype.
fn refused_by_rule(operation: &str, dtype: &str) -> bool {
    !operation.ends_with("_index_dtype") && !can_require_grad(dtype)
}

/// The probe's pairs and the table agree: LibTorch refuses exactly the `LIBTORCH_GAPS` and
/// `STRUCTURAL_REFUSALS` forward pairs, refuses the backward pass of every other answered pair on a
/// dtype that cannot require a gradient and of the listed backward pairs, and nothing else; the
/// constructors have no operand and so no backward pass to observe.
#[test]
fn libtorch_acceptance_structural() {
    let probes = probes();
    let observations = observe_all(&probes);

    assert_eq!(
        observations.len(),
        probes.iter().map(Probe::observation_count).sum::<usize>(),
        "the shim declined a structural probe"
    );
    assert_eq!(probes.len(), 52, "52 operation/index configurations");

    let listed = |operation: &str, dtype: &str| {
        STRUCTURAL_REFUSALS
            .iter()
            .find(|entry| entry.operation == operation && entry.dtype == dtype)
    };

    for entry in &observations {
        let (operation, dtype) = (entry.operation, entry.dtype);
        let forward = !libtorch_answers(operation, dtype)
            || listed(operation, dtype).is_some_and(|row| row.forward);
        assert_eq!(
            entry.forward_refused, forward,
            "forward {operation} on {dtype}"
        );

        if (dtype == "f32" || dtype == "f64") && !operation.ends_with("_index_dtype") {
            assert!(!forward, "{operation} must answer on {dtype}");
        }

        if forward || entry.backward == Backward::HostDependent || !output_has_gradient(operation) {
            continue;
        }

        let backward = refused_by_rule(operation, dtype)
            || listed(operation, dtype).is_some_and(|row| row.backward);
        assert_eq!(
            entry.backward == Backward::Refused,
            backward,
            "backward {operation} on {dtype}"
        );
    }

    // The table holds no pair the probe did not observe (a stale row) and repeats no gap.
    for entry in STRUCTURAL_REFUSALS {
        assert!(
            observations
                .iter()
                .any(|seen| seen.operation == entry.operation && seen.dtype == entry.dtype),
            "{entry:?}"
        );
        assert!(
            libtorch_answers(entry.operation, entry.dtype),
            "{entry:?} repeats a gap"
        );
    }

    let names: std::collections::BTreeSet<&str> = probes.iter().map(|probe| probe.name).collect();
    for gap in LIBTORCH_GAPS
        .iter()
        .filter(|gap| names.contains(gap.operation))
    {
        assert!(
            observations
                .iter()
                .any(|entry| entry.operation == gap.operation
                    && entry.dtype == gap.dtype
                    && entry.forward_refused),
            "{gap:?} is stale"
        );
        assert!(
            listed(gap.operation, gap.dtype).is_none(),
            "{gap:?} is listed twice"
        );
    }
}

/// The typed native recipe retains every required literal, shape and defined zero VJP.
#[test]
fn typed_constants_native_literals_and_fill_gradients() {
    use crate::correctness::construction::constant_scenarios;
    use crate::worker::{CaseRequest, GradSlot, ProtocolLimits, RunKind, WorkerOutcome};

    let mut forwards = 0;
    let mut gradients = 0;
    let mut gaps = 0;

    for scenario in constant_scenarios() {
        let mut request = CaseRequest::new(
            scenario.name(),
            (scenario.family, "typed-1.0.0"),
            (scenario.attributes(), scenario.fixture().encode().unwrap()),
        );

        if scenario.gradient {
            request = request
                .with_run_kind(RunKind::Vjp)
                .with_seed(scenario.seed());
        }

        let result = crate::worker::probe_native_case(&request, ProtocolLimits::default());

        if !scenario.has_reference() {
            assert!(
                result.is_err(),
                "{} must remain a native gap",
                scenario.name()
            );
            gaps += 1;
            continue;
        }

        let outcome = result.unwrap_or_else(|error| panic!("{}: {error}", scenario.name()));
        let (outputs, grads) = match outcome {
            WorkerOutcome::Checked { outputs, grads, .. } => (outputs, grads),
            WorkerOutcome::Outputs(outputs) if !scenario.gradient => (outputs, Vec::new()),
            _ => panic!("{}: {outcome:?}", scenario.name()),
        };

        assert_eq!(outputs, [scenario.expected()], "{}", scenario.name());

        if scenario.gradient {
            assert_eq!(
                grads,
                [GradSlot::Defined(scenario.expected_gradient())],
                "{}: destination gradient must be a defined positive zero",
                scenario.name(),
            );

            let legacy = CaseRequest::new(
                format!("legacy_{}", scenario.name()),
                ("fill", "1.0.0"),
                (
                    1.0f32.to_le_bytes().to_vec(),
                    scenario.fixture().encode().unwrap(),
                ),
            )
            .with_run_kind(RunKind::Vjp)
            .with_seed(scenario.seed());
            let legacy = crate::worker::probe_native_case(&legacy, ProtocolLimits::default())
                .unwrap_or_else(|error| panic!("legacy {}: {error}", scenario.name()));
            let WorkerOutcome::Checked { grads, .. } = legacy else {
                panic!("legacy {}: {legacy:?}", scenario.name());
            };
            assert_eq!(grads, [GradSlot::Defined(scenario.expected_gradient())]);
            gradients += 1;
        } else {
            forwards += 1;
        }
    }

    assert_eq!((forwards, gradients, gaps), (315, 18, 42));
}

#[test]
fn allocation_helpers_native_metadata_overwrite_literals_and_detachment() {
    use crate::correctness::allocation_scenarios;
    use crate::worker::{CaseRequest, ProtocolLimits, WorkerOutcome};

    for scenario in allocation_scenarios() {
        let request = CaseRequest::new(
            scenario.name(),
            (scenario.family, "allocation-1.0.0"),
            (scenario.attributes(), scenario.fixture().encode().unwrap()),
        );

        let result = crate::worker::probe_native_case(&request, ProtocolLimits::default());

        if !scenario.has_reference() {
            assert!(result.is_err(), "{}", scenario.name());
            continue;
        }

        let outcome = result.unwrap_or_else(|error| panic!("{}: {error}", scenario.name()));
        match outcome {
            WorkerOutcome::Checked { outputs, grads, .. } => {
                assert_eq!(outputs, [scenario.expected()], "{}", scenario.name());
                assert!(grads.is_empty());
            }
            WorkerOutcome::Outputs(outputs) => {
                assert_eq!(outputs, [scenario.expected()], "{}", scenario.name())
            }
            _ => panic!("{}: {outcome:?}", scenario.name()),
        }
    }
}
