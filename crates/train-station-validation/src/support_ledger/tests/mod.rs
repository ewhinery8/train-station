//! Tests for the support ledger: release findings, classification, committed files, the JSON schema and the output-domain table.

pub(super) mod complex_unary;
pub(super) mod coverage_tests;
pub(super) mod crosswalk;
pub(super) mod extrema;
pub(super) mod floor;
pub(super) mod logsumexp;
pub(super) mod mask_reduce;
pub(super) mod norm;
pub(super) mod parity_tests;
pub(super) mod softmax;
pub(super) mod verdict;
pub(super) mod view;

use std::sync::OnceLock;

use super::*;
use crate::correctness::{CheckKind, Ledger, ReferenceNote};
use crate::report::JsonValue;
use crate::support_ledger::spec::{
    COMPOSITION_ROWS, CompositionRow, NO_VJP_CELLS, Need, OUTPUT_DOMAINS, Primitive, PrimitiveKind,
};

const FORWARD: &[CheckKind] = &[CheckKind::ForwardValues];
const F32_BOTH: &[Need] = &[
    Need {
        dtype: "f32",
        mode: Mode::Forward,
    },
    Need {
        dtype: "f32",
        mode: Mode::Vjp,
    },
];

fn row(family: &str, order: u32, kind: ObligationKind) -> LedgerRow {
    LedgerRow::new(
        (family, order, "path", "scenario"),
        kind,
        (ReferenceNote::Available, FORWARD),
    )
}

fn fact(name: &str, derivative_rule: bool) -> OperationFact {
    OperationFact {
        name: name.to_string(),
        version: "1.0.0".to_string(),
        derivative_rule,
        derivative_edges: derivative_rule,
        dtypes: Some(vec!["f32".to_string()]),
        devices: None,
        kernels: 1,
    }
}

fn facts(names: &[&str]) -> CatalogFacts {
    CatalogFacts::new(
        names.iter().map(|name| fact(name, true)).collect(),
        ["f32", "bool", "i64"].map(str::to_string).to_vec(),
        vec!["cpu".to_string()],
    )
}

static PLANTED: [Primitive; 4] = [
    Primitive {
        name: "add",
        kind: PrimitiveKind::Operation,
        required: true,
        needs: F32_BOTH,
        evidence: &[],
        note: "",
    },
    Primitive {
        name: "ghost",
        kind: PrimitiveKind::Operation,
        required: true,
        needs: F32_BOTH,
        evidence: &[],
        note: "",
    },
    Primitive {
        name: "ghost_alternative",
        kind: PrimitiveKind::Operation,
        required: false,
        needs: F32_BOTH,
        evidence: &[],
        note: "",
    },
    Primitive {
        name: "reshape",
        kind: PrimitiveKind::Api,
        required: true,
        needs: &[],
        evidence: &["no/such/file.rs"],
        note: "",
    },
];

fn planted_row() -> CompositionRow {
    CompositionRow {
        number: 1,
        name: "planted",
        primitives: &PLANTED,
        recipes: &["no/such/guide.md"],
        tests: &[],
    }
}

fn synthetic(rows: &[LedgerRow], names: &[&str]) -> SupportLedger {
    SupportLedger::assemble(rows, facts(names), (&[planted_row()], &workspace_root()))
}

#[test]
fn a_planted_missing_primitive_cell_path_and_evidence_block_release() {
    let ledger = synthetic(&[row("add", 0, ObligationKind::SupportedDomain)], &["add"]);
    let found: Vec<(String, Option<&str>, Option<&str>)> = ledger
        .blocking()
        .iter()
        .map(|finding| {
            (
                finding.primitive.clone(),
                finding.dtype,
                finding.mode.map(Mode::as_str),
            )
        })
        .collect();

    let expect = |name: &str, dtype, mode| {
        assert!(
            found
                .iter()
                .any(|item| item.0 == name && item.1 == dtype && item.2 == mode),
            "{name}: {found:?}"
        );
    };

    expect("add", Some("f32"), Some("vjp"));
    expect("ghost", None, None);
    expect("no/such/guide.md", None, None);
    expect("reshape", None, None);
    assert!(
        found.iter().all(|item| item.0 != "ghost_alternative"),
        "an alternative never blocks"
    );

    assert!(!ledger.is_complete());
    let document = document(&ledger).expect("document");
    let verdict = document.as_object().unwrap().get("release").unwrap();

    assert_eq!(
        verdict
            .as_object()
            .unwrap()
            .get("verdict")
            .and_then(JsonValue::as_str),
        Some("blocked")
    );
}

#[test]
fn a_complete_synthetic_ledger_has_no_findings() {
    let rows = [
        row("add", 0, ObligationKind::SupportedDomain),
        row("add", 1, ObligationKind::SupportedDomain),
        LedgerRow::new_typed(
            ("add", 0, "path", "scenario", "bool"),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, FORWARD),
        ),
        LedgerRow::new_typed(
            ("add", 0, "path", "scenario", "i64"),
            ObligationKind::SupportedDomain,
            (ReferenceNote::Available, FORWARD),
        ),
    ];

    let spec = CompositionRow {
        primitives: &PLANTED[..1],
        recipes: &[],
        ..planted_row()
    };
    let ledger = SupportLedger::assemble(&rows, facts(&["add"]), (&[spec], &workspace_root()));

    assert!(ledger.blocking().is_empty(), "{:?}", ledger.blocking());
    assert!(ledger.is_complete());
}

#[test]
fn registered_operations_without_rows_are_unclassified_not_supported() {
    let rows = [row("add", 0, ObligationKind::SupportedDomain)];
    let ledger = synthetic(&rows, &["add", "mystery", "mul"]);

    assert_eq!(ledger.unclassified(), ["mul", "mystery"]);
    let mystery = &ledger.grid.entries["mystery"];
    assert!(mystery.cells.is_empty());
    assert_eq!(mystery.cpu("f32", Mode::Forward), Status::Unsupported);

    let unclassified = ledger.facts.operation("mystery").is_some();
    assert!(unclassified && !ledger.is_complete());

    // Generation and `--check` refuse an unclassified operation instead of printing it.
    let refused = render(&ledger).expect_err("unclassified operations stop generation");
    assert!(refused.to_string().contains("mul, mystery"), "{refused}");
}

#[test]
fn typed_extrema_rows_support_real_cells_and_keep_arg_reductions_detached() {
    let ledger = current();

    for name in ["min", "max", "argmin", "argmax"] {
        let entry = &ledger.grid.entries[name];
        for dtype in ["f64", "f16", "bf16"] {
            assert_eq!(
                entry.cpu(dtype, Mode::Forward),
                Status::Supported,
                "{name}/{dtype}"
            );
            if matches!(name, "min" | "max") {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Supported,
                    "{name}/{dtype}"
                );
            } else {
                assert!(entry.cells.keys().all(|key| key.2 != Mode::Vjp), "{name}");
            }
        }
    }
}

#[test]
fn suffix_families_alias_and_gaps_resolve_to_one_entry_each() {
    let rows = [
        row("add_int", 0, ObligationKind::SupportedDomain),
        row("add_f64", 1, ObligationKind::SupportedDomain),
        row("copy", 0, ObligationKind::SupportedDomain),
        row("select", 0, ObligationKind::SupportedDomain),
        LedgerRow::new(
            ("add", 0, "add_cuda", "cuda"),
            ObligationKind::FutureGap,
            (ReferenceNote::Unavailable, FORWARD),
        ),
    ];

    let ledger = synthetic(&rows, &["add", "copy_f32", "pow_tangents"]);
    let entries = &ledger.grid.entries;

    assert_eq!(entries["add"].kind.as_str(), "operation");
    assert_eq!(entries["add"].families, ["add", "add_f64", "add_int"]);
    assert_eq!(entries["copy_f32"].families, ["copy"]);
    assert_eq!(entries["select"].kind.as_str(), "ledger_only");
    assert_eq!(
        entries["add"].status(&("f32".to_string(), "cuda", Mode::Forward)),
        Status::HardwareDeferred
    );
    assert_eq!(
        entries["add"].status(&("f32".to_string(), "cuda", Mode::Vjp)),
        Status::HardwareDeferred
    );
    assert_eq!(ledger.unclassified(), ["pow_tangents"]);
}

/// Unique operation names in the provider's preflighted kernel specifications.
fn registered_in(source: &str) -> Vec<String> {
    let mut names = Vec::new();

    for line in source.lines() {
        if let Some(rest) = line.trim().strip_prefix("spec(\"") {
            names.push(rest.split('"').next().expect("name").to_string());
        }
    }

    names.sort();
    names.dedup();

    names
}

fn provider_registered_operations() -> Vec<String> {
    let path = workspace_root().join("crates/train-station/src/cuda/kernels.rs");
    registered_in(&std::fs::read_to_string(&path).expect("provider source"))
}

#[test]
fn cuda_cells_are_the_providers_registered_operations_and_stay_deferred() {
    assert_eq!(provider_registered_operations(), ["add", "matmul", "mul"]);

    // Planted faults: a source that drops mul, or adds an operation, no longer matches.
    let dropped = "spec(\"add\", scalar, priority),\n\
                   spec(\"add\", VECTOR_KERNEL, priority + 1),\n\
                   spec(\"matmul\", scalar, priority),\n";
    assert_eq!(registered_in(dropped), ["add", "matmul"]);
    assert_ne!(registered_in(dropped), provider_registered_operations());

    let added = format!(
        "{dropped}spec(\"mul\", \"1.0.0\", priority),\n\
                         spec(\"sum\", \"1.0.0\", priority),\n"
    );
    assert_eq!(registered_in(&added), ["add", "matmul", "mul", "sum"]);
    assert_ne!(registered_in(&added), provider_registered_operations());

    let mut declared: Vec<String> = spec::CUDA_OPERATIONS
        .iter()
        .map(|n| n.to_string())
        .collect();
    declared.sort();
    assert_eq!(declared, provider_registered_operations());

    let rows = [
        row("add", 0, ObligationKind::SupportedDomain),
        row("mul", 0, ObligationKind::SupportedDomain),
        row("matmul", 0, ObligationKind::SupportedDomain),
        row("sub", 0, ObligationKind::SupportedDomain),
    ];
    let ledger = synthetic(&rows, &["add", "mul", "matmul", "sub"]);

    for name in ["add", "mul", "matmul"] {
        for mode in [Mode::Forward, Mode::Vjp] {
            let key = ("f32".to_string(), "cuda", mode);
            assert_eq!(
                ledger.grid.entries[name].status(&key),
                Status::HardwareDeferred,
                "{name} {mode:?}"
            );

            // Deferred, never supported: no other dtype gains a CUDA cell.
            let wide = ("f64".to_string(), "cuda", mode);
            assert_eq!(ledger.grid.entries[name].status(&wide), Status::Unsupported);
        }
    }

    for mode in [Mode::Forward, Mode::Vjp] {
        let key = ("f32".to_string(), "cuda", mode);
        assert_eq!(ledger.grid.entries["sub"].status(&key), Status::Unsupported);
    }
}

#[test]
fn output_does_not_depend_on_row_order() {
    let mut rows = vec![
        row("add", 0, ObligationKind::SupportedDomain),
        row("add", 1, ObligationKind::SupportedDomain),
        row("add", 0, ObligationKind::ReferenceGap),
        row("select", 1, ObligationKind::WorkspaceDivergence),
        row("copy", 0, ObligationKind::FutureGap),
    ];

    let first = render(&synthetic(&rows, &["add", "copy_f32"])).expect("render");
    rows.reverse();
    let second = render(&synthetic(&rows, &["add", "copy_f32"])).expect("render");

    assert_eq!(first, second);
    assert_eq!(
        first,
        render(&synthetic(&rows, &["copy_f32", "add"])).expect("render")
    );
}

fn schema() -> JsonValue {
    let path = default_directory().join("support-ledger.schema.json");
    parse_json(&std::fs::read(path).expect("schema file")).expect("schema parses")
}

/// The subset of JSON Schema that the committed schema uses.
struct Checker<'a> {
    root: &'a JsonValue,
    errors: Vec<String>,
}

impl Checker<'_> {
    fn conforms(&mut self, (schema, value): (&JsonValue, &JsonValue), at: &str) {
        let keyword = |name: &str| schema.as_object().and_then(|object| object.get(name));

        if let Some(reference) = keyword("$ref").and_then(JsonValue::as_str) {
            let name = reference.strip_prefix("#/$defs/").expect("local reference");
            let target = self
                .root
                .as_object()
                .unwrap()
                .get("$defs")
                .unwrap()
                .as_object()
                .unwrap()
                .get(name)
                .expect("definition");
            return self.conforms((target, value), at);
        }

        if let Some(constant) = keyword("const")
            && constant != value
        {
            self.errors.push(format!("{at}: not the constant"));
        }

        if let Some(allowed) = keyword("enum").and_then(JsonValue::as_array)
            && !allowed.contains(value)
        {
            self.errors.push(format!("{at}: not in the enum"));
        }

        if let Some(types) = keyword("type") {
            let wanted: Vec<&str> = match types {
                JsonValue::String(one) => vec![one.as_str()],
                other => other
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|name| name.as_str().unwrap())
                    .collect(),
            };

            let actual = match value {
                JsonValue::Null => "null",
                JsonValue::Bool(_) => "boolean",
                JsonValue::Number(number) if number.as_integer().is_some() => "integer",
                JsonValue::Number(_) => "number",
                JsonValue::String(_) => "string",
                JsonValue::Array(_) => "array",
                JsonValue::Object(_) => "object",
            };

            if !wanted.contains(&actual) {
                self.errors
                    .push(format!("{at}: {actual} is not {wanted:?}"));
                return;
            }
        }

        if let Some(integer) = value.as_number().and_then(|n| n.as_integer()) {
            for (name, below) in [("minimum", true), ("maximum", false)] {
                if let Some(bound) = keyword(name)
                    .and_then(JsonValue::as_number)
                    .and_then(|n| n.as_integer())
                    && (if below {
                        integer < bound
                    } else {
                        integer > bound
                    })
                {
                    self.errors.push(format!("{at}: {integer} violates {name}"));
                }
            }
        }

        if let (Some(items), Some(values)) = (keyword("items"), value.as_array()) {
            for (index, item) in values.iter().enumerate() {
                self.conforms((items, item), &format!("{at}[{index}]"));
            }
        }

        if let Some(object) = value.as_object() {
            let required = keyword("required")
                .and_then(JsonValue::as_array)
                .unwrap_or(&[]);

            for name in required.iter().filter_map(JsonValue::as_str) {
                if !object.contains(name) {
                    self.errors.push(format!("{at}: missing {name}"));
                }
            }

            let properties = keyword("properties").and_then(JsonValue::as_object);
            for (key, item) in object.fields() {
                match properties.and_then(|known| known.get(key)) {
                    Some(sub) => self.conforms((sub, item), &format!("{at}.{key}")),
                    None if keyword("additionalProperties").and_then(JsonValue::as_bool)
                        == Some(false) =>
                    {
                        self.errors.push(format!("{at}: unexpected {key}"));
                    }
                    None => {}
                }
            }
        }
    }
}

fn violations(value: &JsonValue) -> Vec<String> {
    let schema = schema();

    let mut checker = Checker {
        root: &schema,
        errors: Vec::new(),
    };

    checker.conforms((&schema, value), "$");

    checker.errors
}

#[test]
fn the_document_validates_against_the_committed_schema_and_faults_are_caught() {
    let rows = [
        row("add", 0, ObligationKind::SupportedDomain),
        row("add", 1, ObligationKind::SupportedDomain),
        row("select", 1, ObligationKind::SupportedDomain),
    ];
    // An unclassified entry still validates: the schema describes every kind.
    let ledger = synthetic(&rows, &["add", "mystery"]);
    let json = pretty::pretty(&document(&ledger).expect("document")).expect("pretty");
    let value = parse_json(json.as_bytes()).expect("parse");

    assert_eq!(violations(&value), Vec::<String>::new());

    for (from, to) in [
        ("\"supported\"", "\"bogus\""),
        (
            "\"schema_version\": \"2.0.0\"",
            "\"schema_version\": \"3.0.0\"",
        ),
        ("\"verdict\"", "\"verdictx\""),
        ("\"decisions\"", "\"decision\""),
    ] {
        let broken = parse_json(json.replacen(from, to, 1).as_bytes()).expect("parse");
        assert!(!violations(&broken).is_empty(), "{from}");
    }
}

#[test]
fn the_summary_is_a_function_of_the_json_alone() {
    let rows = [row("add", 0, ObligationKind::SupportedDomain)];
    let rendered = render(&synthetic(&rows, &["add"])).expect("render");
    let parsed = parse_json(rendered.json.as_bytes()).expect("parse");

    assert_eq!(rendered.summary, summary::render(&parsed));
    assert!(rendered.summary.contains("| `add` |"));
    assert!(rendered.summary.contains("| planted | **Blocked**"));
    assert!(rendered.summary.contains("## Open gaps"));
}

fn shipping() -> &'static Ledger {
    static LEDGER: OnceLock<Ledger> = OnceLock::new();
    LEDGER.get_or_init(shipping_ledger)
}

fn current() -> SupportLedger {
    SupportLedger::assemble(
        shipping().rows(),
        CatalogFacts::from_default_runtime().expect("catalog"),
        (COMPOSITION_ROWS, &workspace_root()),
    )
}

#[test]
fn committed_files_equal_the_generated_ledger_and_validate() {
    let ledger = current();
    let rendered = render(&ledger).expect("render");
    let directory = default_directory();

    for (file, generated) in [
        (JSON_FILE, &rendered.json),
        (SUMMARY_FILE, &rendered.summary),
    ] {
        let committed = std::fs::read_to_string(directory.join(file)).expect("committed file");
        assert!(
            committed == *generated,
            "{file} differs from the generator output; run `train-station-validate ledger`"
        );
    }

    let value = parse_json(rendered.json.as_bytes()).expect("parse");
    assert_eq!(violations(&value), Vec::<String>::new());
    assert_eq!(COMPOSITION_ROWS.len(), 17);
    assert!(ledger.unclassified().is_empty());
    readable_summary(&rendered.summary);
    assert_eq!(
        render(&current()).expect("render"),
        rendered,
        "generation is deterministic"
    );

    // The real run records its blocking findings; completeness is the release gate's job.
    let release = value
        .as_object()
        .and_then(|object| object.get("release"))
        .unwrap();
    let verdict = release
        .as_object()
        .and_then(|object| object.get("verdict"))
        .and_then(JsonValue::as_str);

    assert_eq!(
        verdict,
        Some(if ledger.is_complete() {
            "complete"
        } else {
            "blocked"
        })
    );

    // The core accessor reports both polarities of a derivative registration.
    assert!(
        ledger
            .facts
            .operation("add")
            .is_some_and(|fact| fact.derivative_rule)
    );
    assert!(
        ledger
            .facts
            .operation("arange")
            .is_some_and(|fact| !fact.derivative_rule)
    );

    let planted = SupportLedger::assemble(
        shipping().rows(),
        CatalogFacts::from_default_runtime().expect("catalog"),
        (&[planted_row()], &workspace_root()),
    );
    let ghost = planted
        .blocking()
        .into_iter()
        .find(|finding| finding.primitive == "ghost");
    assert!(ghost.is_some_and(|finding| finding.reason.contains("not registered")));

    let add_vjp = |item: &Blocking| item.primitive == "add" && item.mode == Some(Mode::Vjp);
    assert!(
        !planted.blocking().iter().any(add_vjp),
        "the real add VJP cell is supported"
    );
}

/// The committed summary stays short and free of development-plan bookkeeping. The matrix grows
/// one line per operation; everything before it stays within a screenful or two.
fn readable_summary(summary: &str) {
    let (prose, matrix) = summary
        .split_once("## Operation matrix")
        .expect("operation matrix");
    let lines = prose.lines().count();
    assert!(lines <= 120, "{lines} lines before the operation matrix");
    assert!(
        matrix.lines().count() > 100,
        "the matrix lists every operation"
    );

    for heading in [
        "## Dtypes",
        "## Model building blocks",
        "## Differences from PyTorch",
        "## Optional CUDA provider",
        "## Operation matrix",
    ] {
        assert!(summary.contains(heading), "{heading}");
    }

    for jargon in [
        "Steps",
        "steps",
        "D1 ",
        "obligation",
        "verdict",
        "Required tier",
        "Optional tiers",
        "DIV-",
    ] {
        assert!(!summary.contains(jargon), "{jargon}");
    }
}

#[test]
fn every_path_the_specification_names_exists() {
    let root = workspace_root();

    for row in COMPOSITION_ROWS {
        let named = row.recipes.iter().chain(row.tests);
        let evidence = row
            .primitives
            .iter()
            .flat_map(|primitive| primitive.evidence);

        for path in named.chain(evidence) {
            assert!(root.join(path).is_file(), "row {}: {path}", row.number);
        }
    }
}

#[test]
fn a_constructors_any_input_domain_is_not_an_output_claim() {
    let mut planted = fact("arange", false);
    planted.dtypes = None;

    let ledger = SupportLedger::assemble(
        &[row("arange", 0, ObligationKind::SupportedDomain)],
        CatalogFacts::new(
            vec![planted],
            ["f32", "bool", "i64"].map(str::to_string).to_vec(),
            vec!["cpu".to_string()],
        ),
        (&[planted_row()], &workspace_root()),
    );

    let cells: Vec<&str> = ledger.grid.entries["arange"]
        .cells
        .keys()
        .map(|key| key.0.as_str())
        .collect();

    assert_eq!(
        cells,
        ["f32", "i64"],
        "Bool is refused by arange, not declared"
    );
}

#[test]
fn the_output_domain_table_is_what_the_real_constructor_accepts() {
    use train_station::{
        Arange, BF16_DTYPE, BOOL_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, F16_DTYPE, F32_DTYPE,
        F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorOptions,
        U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
    };

    let catalog = CatalogFacts::from_default_runtime().expect("catalog");
    let dtypes: [&'static Dtype; 17] = [
        &F32_DTYPE,
        &BOOL_DTYPE,
        &I64_DTYPE,
        &F64_DTYPE,
        &I8_DTYPE,
        &U8_DTYPE,
        &I16_DTYPE,
        &U16_DTYPE,
        &I32_DTYPE,
        &U32_DTYPE,
        &U64_DTYPE,
        &I128_DTYPE,
        &U128_DTYPE,
        &F16_DTYPE,
        &BF16_DTYPE,
        &C64_DTYPE,
        &C128_DTYPE,
    ];
    let names: Vec<&str> = dtypes.iter().map(|dtype| dtype.name()).collect();
    assert_eq!(
        names,
        catalog
            .dtypes()
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        "the probe covers every catalog dtype in catalog order"
    );

    for family in [
        "arange", "linspace", "uniform", "normal", "randint", "randperm",
    ] {
        let (_, domain) = OUTPUT_DOMAINS
            .iter()
            .find(|(name, _)| *name == family)
            .expect("constructor entry");

        for dtype in dtypes {
            let options = TensorOptions::new(dtype);
            let generator = train_station::GeneratorState::new(1).with_counter(0);
            let distribution = train_station::Distribution::new(0.0, 1.0);

            let produced = match family {
                "arange" => Tensor::arange_with(Arange::new(0i64, 3, 1), options),
                "linspace" => Tensor::linspace_with(0.0, 1.0, 3, options),
                "uniform" => Tensor::uniform_with(&[3], generator, distribution, options),
                "randint" => Tensor::randint_with(
                    &[3],
                    generator,
                    train_station::IntegerRange::new(0, if dtype == &BOOL_DTYPE { 2 } else { 5 }),
                    options,
                ),
                "randperm" => Tensor::randperm_with(3, generator, options),
                _ => Tensor::normal_with(&[3], generator, distribution, options),
            };

            assert_eq!(
                produced.is_ok(),
                domain.contains(&dtype.name()),
                "{family} into {} disagrees with OUTPUT_DOMAINS",
                dtype.name()
            );

            match produced {
                Ok(tensor) => assert_eq!(tensor.dtype(), dtype),
                Err(error) => assert_eq!(error.kind(), train_station::ErrorKind::Dtype),
            }
        }
    }
}

#[test]
fn linspace_defaults_to_f32_and_declares_real_integer_and_complex_outputs() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "linspace")
        .expect("linspace entry");
    let produced = train_station::Tensor::linspace(0.0, 1.0, 3).expect("linspace");
    assert_eq!(produced.dtype().name(), "f32");
    assert_eq!(
        *domain,
        [
            "f32", "f64", "f16", "bf16", "i8", "u8", "i16", "i32", "i64", "c64", "c128"
        ]
    );

    let mut planted = fact("linspace", false);
    planted.dtypes = None;
    let ledger = SupportLedger::assemble(
        &[row("linspace", 0, ObligationKind::SupportedDomain)],
        CatalogFacts::new(
            vec![planted],
            ["f32", "f64", "f16", "bf16", "bool", "i64", "c64", "c128"]
                .map(str::to_string)
                .to_vec(),
            vec!["cpu".to_string()],
        ),
        (&[planted_row()], &workspace_root()),
    );

    let cells: Vec<&str> = ledger.grid.entries["linspace"]
        .cells
        .keys()
        .map(|key| key.0.as_str())
        .collect();

    assert_eq!(
        cells,
        ["bf16", "c128", "c64", "f16", "f32", "f64", "i64"],
        "the planted catalog declares every admitted output and refuses Bool"
    );

    for dtype in *domain {
        assert_eq!(
            current().grid.entries["linspace"].cpu(dtype, Mode::Forward),
            Status::Supported
        );
        assert_eq!(
            current().grid.entries["linspace"].cpu(dtype, Mode::Vjp),
            Status::Unsupported
        );
    }
}

#[test]
fn uniform_defaults_to_f32_and_declares_real_and_complex_outputs() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "uniform")
        .expect("uniform entry");
    let produced = train_station::Tensor::uniform(
        &[3],
        train_station::GeneratorState::new(1).with_counter(0),
        train_station::Distribution::new(0.0, 1.0),
    )
    .expect("uniform");
    assert_eq!(produced.dtype().name(), "f32");
    assert_eq!(*domain, ["f32", "f64", "f16", "bf16", "c64", "c128"]);

    let mut planted = fact("uniform", false);
    planted.dtypes = None;
    let ledger = SupportLedger::assemble(
        &[row("uniform", 0, ObligationKind::SupportedDomain)],
        CatalogFacts::new(
            vec![planted],
            ["f32", "f64", "f16", "bf16", "bool", "i64", "c64", "c128"]
                .map(str::to_string)
                .to_vec(),
            vec!["cpu".to_string()],
        ),
        (&[planted_row()], &workspace_root()),
    );

    let cells: Vec<&str> = ledger.grid.entries["uniform"]
        .cells
        .keys()
        .map(|key| key.0.as_str())
        .collect();

    assert_eq!(
        cells,
        ["bf16", "c128", "c64", "f16", "f32", "f64"],
        "only real and complex floating outputs are declared"
    );

    for dtype in *domain {
        assert_eq!(
            current().grid.entries["uniform"].cpu(dtype, Mode::Forward),
            Status::Supported
        );
        assert_eq!(
            current().grid.entries["uniform"].cpu(dtype, Mode::Vjp),
            Status::Unsupported
        );
    }
}

#[test]
fn normal_defaults_to_f32_and_declares_real_and_complex_outputs() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "normal")
        .expect("normal entry");
    let produced = train_station::Tensor::normal(
        &[3],
        train_station::GeneratorState::new(1).with_counter(0),
        train_station::Distribution::new(0.0, 1.0),
    )
    .expect("normal");
    assert_eq!(produced.dtype().name(), "f32");
    assert_eq!(*domain, ["f32", "f64", "f16", "bf16", "c64", "c128"]);

    let mut planted = fact("normal", false);
    planted.dtypes = None;
    let ledger = SupportLedger::assemble(
        &[row("normal", 0, ObligationKind::SupportedDomain)],
        CatalogFacts::new(
            vec![planted],
            ["f32", "f64", "f16", "bf16", "bool", "i64", "c64", "c128"]
                .map(str::to_string)
                .to_vec(),
            vec!["cpu".to_string()],
        ),
        (&[planted_row()], &workspace_root()),
    );

    let cells: Vec<&str> = ledger.grid.entries["normal"]
        .cells
        .keys()
        .map(|key| key.0.as_str())
        .collect();

    assert_eq!(
        cells,
        ["bf16", "c128", "c64", "f16", "f32", "f64"],
        "only real and complex floating outputs are declared"
    );

    for dtype in *domain {
        assert_eq!(
            current().grid.entries["normal"].cpu(dtype, Mode::Forward),
            Status::Supported
        );
        assert_eq!(
            current().grid.entries["normal"].cpu(dtype, Mode::Vjp),
            Status::Unsupported
        );
    }
}

/// Plants one supported row per output dtype and returns the declared cell dtypes, which must be
/// exactly the output domain; catalog dtypes outside it stay undeclared.
fn declared_cells(family: &str, domain: &[&'static str]) -> Vec<String> {
    let mut planted = fact(family, false);
    planted.dtypes = None;

    let rows: Vec<LedgerRow> = domain
        .iter()
        .map(|dtype| {
            LedgerRow::new_typed(
                (family, 0, "path", &format!("scenario_{dtype}"), *dtype),
                ObligationKind::SupportedDomain,
                (ReferenceNote::Available, FORWARD),
            )
        })
        .collect();

    let ledger = SupportLedger::assemble(
        &rows,
        CatalogFacts::new(
            vec![planted],
            [
                "f32", "bool", "i64", "f64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128",
                "u128", "f16", "bf16", "c64", "c128",
            ]
            .map(str::to_string)
            .to_vec(),
            vec!["cpu".to_string()],
        ),
        (&[planted_row()], &workspace_root()),
    );

    ledger.grid.entries[family]
        .cells
        .keys()
        .map(|key| key.0.clone())
        .collect()
}

#[test]
fn randint_defaults_to_i64_and_declares_bool_integer_and_real_outputs() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "randint")
        .expect("randint entry");
    let produced = train_station::Tensor::randint(
        &[3],
        train_station::GeneratorState::new(1).with_counter(0),
        train_station::IntegerRange::new(0, 5),
    )
    .expect("randint");
    assert_eq!(produced.dtype().name(), "i64");
    assert_eq!(
        *domain,
        [
            "bool", "i64", "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128", "f32",
            "f64", "f16", "bf16"
        ]
    );

    let mut expected: Vec<&str> = domain.to_vec();
    expected.sort_unstable();
    assert_eq!(
        declared_cells("randint", domain),
        expected,
        "only Bool, integer and real floating outputs are declared"
    );

    let ledger = current();
    let entry = &ledger.grid.entries["randint"];
    for dtype in *domain {
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            if matches!(*dtype, "i128" | "u128") {
                Status::WorkspaceDivergence
            } else {
                Status::Supported
            },
            "randint {dtype} forward"
        );
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported, "{dtype}");
    }
}

#[test]
fn randperm_defaults_to_i64_and_declares_index_and_real_outputs() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "randperm")
        .expect("randperm entry");
    let produced =
        train_station::Tensor::randperm(3, train_station::GeneratorState::new(1).with_counter(0))
            .expect("randperm");
    assert_eq!(produced.dtype().name(), "i64");
    assert_eq!(
        *domain,
        ["i64", "i32", "i8", "u8", "i16", "f32", "f64", "f16", "bf16"]
    );

    let mut expected: Vec<&str> = domain.to_vec();
    expected.sort_unstable();
    assert_eq!(
        declared_cells("randperm", domain),
        expected,
        "only the admitted index and real floating outputs are declared"
    );

    let ledger = current();
    let entry = &ledger.grid.entries["randperm"];
    for dtype in *domain {
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::Supported,
            "randperm {dtype} forward"
        );
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported, "{dtype}");
    }
}

#[test]
fn cross_entropy_preserves_real_logits_and_the_i64_target_is_not_an_output_claim() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "cross_entropy")
        .expect("cross_entropy entry");
    assert_eq!(*domain, ["f32", "f64", "f16", "bf16"]);

    let logits = train_station::Tensor::from_iter([0.0f32, 1.0, 2.0, -1.0, 0.0, 1.0], &[2, 3])
        .expect("logits");
    let target = train_station::Tensor::from_slice(&[0i64, 2]).expect("target");
    let values = [0.0f32, 1.0, 2.0, -1.0, 0.0, 1.0];
    let typed_logits = [
        logits.clone(),
        train_station::Tensor::from_iter(values.map(f64::from), &[2, 3]).expect("F64 logits"),
        train_station::Tensor::from_iter(values.map(train_station::F16::from_f32), &[2, 3])
            .expect("F16 logits"),
        train_station::Tensor::from_iter(values.map(train_station::Bf16::from_f32), &[2, 3])
            .expect("BF16 logits"),
    ];

    for (logits, dtype) in typed_logits.iter().zip(*domain) {
        let loss = logits.cross_entropy(&target).expect("cross_entropy");
        assert_eq!(loss.dtype().name(), *dtype);
    }

    // Integer logits are refused. A float target of another shape is read as class indices and
    // refused as Dtype; a same-shape float is a probability target.
    let integer_logits = train_station::Tensor::from_slice(&[0i64, 1, 2, 3, 4, 5])
        .and_then(|tensor| tensor.reshape(&[2, 3]))
        .expect("integer logits");
    let float_target = train_station::Tensor::from_slice(&[0.0f32, 2.0]).expect("float target");

    for refused in [
        integer_logits.cross_entropy(&target),
        logits.cross_entropy(&float_target),
    ] {
        let Err(error) = refused else {
            panic!("heterogeneous operand dtypes must be refused");
        };
        assert_eq!(error.kind(), train_station::ErrorKind::Dtype);
    }

    // Every real floating forward/VJP cell is covered; I64 is only an operand.
    let ledger = current();
    let registered = ledger.facts.operation("cross_entropy").expect("registered");
    assert_eq!(
        registered.dtypes.as_deref(),
        Some(&["f32", "f64", "f16", "bf16", "i64", "u8"].map(str::to_string)[..])
    );
    let entry = &ledger.grid.entries["cross_entropy"];
    for dtype in *domain {
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::Supported,
            "{dtype}"
        );
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported, "{dtype}");
    }

    assert_eq!(entry.cpu("i64", Mode::Forward), Status::Unsupported);
    assert_eq!(entry.cpu("i64", Mode::Vjp), Status::Unsupported);
    assert_eq!(entry.cpu("u8", Mode::Forward), Status::Unsupported);
    assert_eq!(entry.cpu("u8", Mode::Vjp), Status::Unsupported);

    let cells: Vec<&str> = entry.cells.keys().map(|key| key.0.as_str()).collect();
    assert_eq!(
        cells,
        ["bf16", "bf16", "f16", "f16", "f32", "f32", "f64", "f64"]
    );

    // The generator keys on OUTPUT_DOMAINS: the same two-dtype fact without an entry declares
    // the I64 forward cell, with the entry it does not.
    let declared = |name: &str| {
        let mut planted = fact(name, true);
        planted.dtypes = Some(vec!["f32".to_string(), "i64".to_string()]);
        let ledger = SupportLedger::assemble(
            &[row(name, 0, ObligationKind::SupportedDomain)],
            CatalogFacts::new(
                vec![planted],
                ["f32", "bool", "i64"].map(str::to_string).to_vec(),
                vec!["cpu".to_string()],
            ),
            (&[planted_row()], &workspace_root()),
        );
        ledger.grid.entries[name].cpu("i64", Mode::Forward)
    };

    assert_eq!(declared("cross_entropy"), Status::Unsupported);
    assert_eq!(declared("planted_two_dtype"), Status::DeclaredUnvalidated);
}

#[test]
fn attention_output_is_f32_and_the_bool_mask_operand_is_not_an_output_claim() {
    let (_, domain) = OUTPUT_DOMAINS
        .iter()
        .find(|(name, _)| *name == "scaled_dot_product_attention")
        .expect("scaled_dot_product_attention entry");

    // The real call: F32 query, key and value with a Bool mask give an F32 output.
    let float = |count: usize, shape: &[usize]| {
        train_station::Tensor::from_iter((0..count).map(|index| index as f32 * 0.25), shape)
            .expect("float operand")
    };
    let query = float(6, &[2, 3]);
    let key = float(12, &[4, 3]);
    let value = float(8, &[4, 2]);
    let mask =
        train_station::Tensor::from_bool_slice(&[true, false, true, true, true, false, true, true])
            .and_then(|tensor| tensor.reshape(&[2, 4]))
            .expect("Bool mask");
    let options = train_station::AttentionOptions::new();
    let output = query
        .scaled_dot_product_attention_with(&key, &value, Some(&mask), options)
        .expect("attention with a Bool mask");

    // The ledger lists the four real floating results. This Bool-mask call stays F32.
    assert_eq!(*domain, ["f32", "f64", "f16", "bf16"]);
    assert_eq!(output.dtype().name(), "f32");

    let query_values = query.to_vec::<f32>().expect("query values");
    let key_values = key.to_vec::<f32>().expect("key values");
    let value_values = value.to_vec::<f32>().expect("value values");

    let typed = [
        (query.clone(), key.clone(), value.clone()),
        (
            train_station::Tensor::from_iter(query_values.iter().copied().map(f64::from), &[2, 3])
                .expect("F64 query"),
            train_station::Tensor::from_iter(key_values.iter().copied().map(f64::from), &[4, 3])
                .expect("F64 key"),
            train_station::Tensor::from_iter(value_values.iter().copied().map(f64::from), &[4, 2])
                .expect("F64 value"),
        ),
        (
            train_station::Tensor::from_iter(
                query_values
                    .iter()
                    .copied()
                    .map(train_station::F16::from_f32),
                &[2, 3],
            )
            .expect("F16 query"),
            train_station::Tensor::from_iter(
                key_values.iter().copied().map(train_station::F16::from_f32),
                &[4, 3],
            )
            .expect("F16 key"),
            train_station::Tensor::from_iter(
                value_values
                    .iter()
                    .copied()
                    .map(train_station::F16::from_f32),
                &[4, 2],
            )
            .expect("F16 value"),
        ),
        (
            train_station::Tensor::from_iter(
                query_values
                    .iter()
                    .copied()
                    .map(train_station::Bf16::from_f32),
                &[2, 3],
            )
            .expect("BF16 query"),
            train_station::Tensor::from_iter(
                key_values
                    .iter()
                    .copied()
                    .map(train_station::Bf16::from_f32),
                &[4, 3],
            )
            .expect("BF16 key"),
            train_station::Tensor::from_iter(
                value_values
                    .iter()
                    .copied()
                    .map(train_station::Bf16::from_f32),
                &[4, 2],
            )
            .expect("BF16 value"),
        ),
    ];

    for ((typed_query, typed_key, typed_value), dtype) in typed.iter().zip(*domain) {
        let produced = typed_query
            .scaled_dot_product_attention_with(typed_key, typed_value, Some(&mask), options)
            .expect("typed attention");
        assert_eq!(produced.dtype().name(), *dtype);
    }

    // The Bool dtype is accepted only as the mask: a Bool query, key or value, an I64 query
    // and an I64 mask are refused with a dtype error.
    let boolean = |shape: &[usize]| {
        let count: usize = shape.iter().product();
        train_station::Tensor::from_iter(
            (0..count).map(|index| train_station::Bool(u8::from(index % 3 != 1))),
            shape,
        )
        .expect("Bool operand")
    };
    let integer = |shape: &[usize]| {
        let count: usize = shape.iter().product();
        train_station::Tensor::from_iter(0..count as i64, shape).expect("I64 operand")
    };

    for refused in [
        boolean(&[2, 3]).scaled_dot_product_attention(&key, &value),
        query.scaled_dot_product_attention(&boolean(&[4, 3]), &value),
        query.scaled_dot_product_attention(&key, &boolean(&[4, 2])),
        integer(&[2, 3]).scaled_dot_product_attention(&key, &value),
        query.scaled_dot_product_attention_with(&key, &value, Some(&integer(&[2, 4])), options),
    ] {
        let Err(error) = refused else {
            panic!("a non-F32 query, key, value or a non-Bool, non-F32 mask must be refused");
        };
        assert_eq!(error.kind(), train_station::ErrorKind::Dtype);
    }

    // Shipping rows cover the four output dtypes. The packed registry still names F32 and
    // the Bool mask. Published docs/support-ledger bytes stay at the base until final generation.
    let ledger = current();
    let registered = ledger
        .facts
        .operation("scaled_dot_product_attention")
        .expect("registered");
    assert_eq!(
        registered.dtypes.as_deref(),
        Some(&["f32".to_string(), "bool".to_string()][..])
    );
    let entry = &ledger.grid.entries["scaled_dot_product_attention"];

    for dtype in *domain {
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::Supported,
            "{dtype}"
        );
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported, "{dtype}");
    }

    assert_eq!(entry.cpu("bool", Mode::Forward), Status::Unsupported);

    let cells: Vec<&str> = entry.cells.keys().map(|key| key.0.as_str()).collect();
    assert_eq!(
        cells,
        ["bf16", "bf16", "f16", "f16", "f32", "f32", "f64", "f64"]
    );

    // The generator keys on OUTPUT_DOMAINS: the same two-dtype fact without an entry declares
    // the Bool forward cell, with the entry it does not.
    let declared = |name: &str| {
        let mut planted = fact(name, true);
        planted.dtypes = Some(vec!["f32".to_string(), "bool".to_string()]);
        let ledger = SupportLedger::assemble(
            &[row(name, 0, ObligationKind::SupportedDomain)],
            CatalogFacts::new(
                vec![planted],
                ["f32", "bool", "i64"].map(str::to_string).to_vec(),
                vec!["cpu".to_string()],
            ),
            (&[planted_row()], &workspace_root()),
        );
        ledger.grid.entries[name].cpu("bool", Mode::Forward)
    };

    assert_eq!(
        declared("scaled_dot_product_attention"),
        Status::Unsupported
    );
    assert_eq!(declared("planted_two_dtype"), Status::DeclaredUnvalidated);
}

#[test]
fn masked_fill_preserves_all_value_dtypes_and_requires_a_bool_mask() {
    assert!(
        !OUTPUT_DOMAINS
            .iter()
            .any(|(name, _)| *name == "masked_fill")
    );

    let mask = train_station::Tensor::from_bool_slice(&[true, false]).expect("mask");
    let mut target = train_station::Tensor::from_slice(&[1.0f32, 2.0]).expect("target");
    target.masked_fill_(&mask, 9.0).expect("masked_fill_");
    assert_eq!(target.to_vec::<f32>().expect("values"), [9.0, 2.0]);

    let mut boolean = train_station::Tensor::from_bool_slice(&[false, false]).expect("Bool");
    boolean.masked_fill_(&mask, true).expect("Bool fill");
    assert_eq!(
        boolean
            .to_vec::<train_station::Bool>()
            .expect("Bool values"),
        [train_station::Bool(1), train_station::Bool(0)]
    );

    let mut integer = train_station::Tensor::from_slice(&[1i64, 2]).expect("I64");
    integer.masked_fill_(&mask, 9i64).expect("I64 fill");
    assert_eq!(integer.to_vec::<i64>().expect("I64 values"), [9, 2]);

    for refused_mask in [
        train_station::Tensor::from_slice(&[1.0f32, 0.0]).expect("F32 mask"),
        train_station::Tensor::from_slice(&[1i64, 0]).expect("I64 mask"),
    ] {
        let error = target
            .masked_fill_(&refused_mask, 0.0)
            .expect_err("non-Bool mask");
        assert_eq!(error.kind(), train_station::ErrorKind::Dtype);
    }

    let ledger = current();
    let registered = ledger.facts.operation("masked_fill").expect("registered");
    let dtypes = registered.dtypes.as_ref().expect("dtype domain");
    assert_eq!(dtypes.len(), 17);
    for family in ["masked_fill", "masked_select", "masked_scatter"] {
        let entry = &ledger.grid.entries[family];
        for dtype in dtypes {
            assert!(
                matches!(
                    entry.cpu(dtype, Mode::Forward),
                    Status::Supported | Status::ReferenceGap
                ),
                "{family} {dtype} forward"
            );
            if matches!(
                dtype.as_str(),
                "f32" | "f64" | "f16" | "bf16" | "c64" | "c128"
            ) {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Supported,
                    "{family} {dtype} VJP"
                );
            } else {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Unsupported,
                    "{family} {dtype} VJP"
                );
            }
        }
    }
}

#[test]
fn where_cond_output_and_typed_obligations_cover_the_builtin_domain() {
    assert!(!OUTPUT_DOMAINS.iter().any(|(name, _)| *name == "where_cond"));

    let taken = train_station::Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let other = train_station::Tensor::from_slice(&[5.0f32, 6.0, 7.0, 8.0]).unwrap();
    let condition = train_station::Tensor::from_bool_slice(&[true, false, false, true]).unwrap();
    let result = taken.where_cond(&condition, &other).unwrap();
    assert_eq!(result.dtype().name(), "f32");
    assert_eq!(result.to_vec::<f32>().unwrap(), [1.0, 6.0, 7.0, 4.0]);

    let ledger = current();
    let registered = ledger.facts.operation("where_cond").expect("registered");
    let dtypes = registered.dtypes.as_ref().expect("builtin domain");
    assert_eq!(dtypes.len(), 17);
    let entry = &ledger.grid.entries["where_cond"];

    for dtype in [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "f16", "bf16", "f32", "f64",
        "c64", "c128",
    ] {
        assert!(dtypes.iter().any(|declared| declared == dtype));
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::Supported,
            "{dtype}"
        );
    }
    for dtype in ["f16", "bf16", "f32", "f64", "c64", "c128"] {
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Supported, "{dtype}");
    }
    for dtype in ["i128", "u128"] {
        assert!(dtypes.iter().any(|declared| declared == dtype));
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::ReferenceGap,
            "{dtype}"
        );
    }

    let condition = train_station::Tensor::from_bool_slice(&[true, false]).unwrap();
    let values = train_station::Tensor::from_slice(&[1i64, 2]).unwrap();
    let other = train_station::Tensor::from_slice(&[3i64, 4]).unwrap();

    assert_eq!(
        values
            .where_cond(&condition, &other)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        [1, 4]
    );

    for invalid_condition in [
        values.clone(),
        train_station::Tensor::from_slice(&[1.0f32, 0.0]).unwrap(),
    ] {
        assert_eq!(
            values
                .where_cond(&invalid_condition, &other)
                .err()
                .unwrap()
                .kind(),
            train_station::ErrorKind::Dtype
        );
    }
}

#[test]
fn where_cond_bool_output_declaration_is_no_longer_hidden_by_an_override() {
    let declared = |name: &str| {
        let mut planted = fact(name, true);
        planted.dtypes = Some(vec!["f32".to_string(), "bool".to_string()]);
        let ledger = SupportLedger::assemble(
            &[row(name, 0, ObligationKind::SupportedDomain)],
            CatalogFacts::new(
                vec![planted],
                ["f32", "bool", "i64"].map(str::to_string).to_vec(),
                vec!["cpu".to_string()],
            ),
            (&[planted_row()], &workspace_root()),
        );
        ledger.grid.entries[name].cpu("bool", Mode::Forward)
    };

    assert_eq!(declared("where_cond"), Status::DeclaredUnvalidated);
    assert_eq!(declared("planted_two_dtype"), Status::DeclaredUnvalidated);
}

#[test]
fn scatter_and_scatter_add_obligations_cover_the_builtin_domain() {
    use train_station::{Bool, ErrorKind, Scatter, Tensor};

    assert!(
        !OUTPUT_DOMAINS
            .iter()
            .any(|(name, _)| *name == "scatter_add")
    );

    // The real call: an F32 target and source and an I64 index yield an F32 result.
    let target = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).expect("F32 target");
    let source = Tensor::from_slice(&[10.0f32, 20.0, 30.0]).expect("F32 source");
    let index = Tensor::from_slice(&[0i64, 3, 0]).expect("I64 index");
    let result = target
        .scatter_add(Scatter {
            dim: 0,
            index: &index,
            source: &source,
        })
        .expect("scatter_add");
    assert_eq!(result.dtype().name(), "f32");
    assert_eq!(
        result.to_vec::<f32>().expect("values"),
        [41.0, 2.0, 3.0, 24.0]
    );

    // Integers wrap and Bool adds as a logical OR, with a same-dtype source.
    let wrapped = Tensor::from_slice(&[127i8, 0])
        .expect("I8 target")
        .scatter_add(Scatter {
            dim: 0,
            index: &Tensor::from_slice(&[0i64]).expect("index"),
            source: &Tensor::from_slice(&[1i8]).expect("I8 source"),
        })
        .expect("I8 scatter_add");
    assert_eq!(wrapped.to_vec::<i8>().expect("values"), [-128, 0]);
    let flags = Tensor::from_bool_slice(&[false, true])
        .expect("Bool target")
        .scatter_add(Scatter {
            dim: 0,
            index: &Tensor::from_slice(&[0i64, 1]).expect("index"),
            source: &Tensor::from_bool_slice(&[true, true]).expect("Bool source"),
        })
        .expect("Bool scatter_add");
    assert_eq!(flags.to_vec::<Bool>().expect("values"), [Bool(1), Bool(1)]);

    // A source of another dtype and a non-I64 index are refused with a dtype error.
    let float = Tensor::from_slice(&[1.0f32, 2.0]).expect("F32 operand");
    let positions = Tensor::from_slice(&[0i64, 1]).expect("I64 operand");
    let kind = |target: &Tensor, index: &Tensor, source: &Tensor| {
        let Err(error) = target.scatter_add(Scatter {
            dim: 0,
            index,
            source,
        }) else {
            panic!("a mismatched source or a non-I64 index must be refused");
        };
        error.kind()
    };
    let integer = Tensor::from_slice(&[1i64, 2]).expect("I64 operand");

    assert_eq!(kind(&float, &positions, &integer), ErrorKind::Dtype);
    assert_eq!(kind(&integer, &positions, &float), ErrorKind::Dtype);
    assert_eq!(kind(&float, &float, &float), ErrorKind::Dtype);

    let ledger = current();
    for family in ["scatter", "scatter_add"] {
        let registered = ledger.facts.operation(family).expect("registered");
        let dtypes = registered.dtypes.as_ref().expect("builtin domain");
        assert_eq!(dtypes.len(), 17, "{family}");
        let entry = &ledger.grid.entries[family];
        for dtype in dtypes {
            let reference_gap = matches!(dtype.as_str(), "i128" | "u128");
            assert_eq!(
                entry.cpu(dtype, Mode::Forward),
                if reference_gap && family == "scatter_add" {
                    Status::ReferenceGap
                } else {
                    Status::Supported
                },
                "{family} {dtype} forward"
            );

            if reference_gap {
                let counts = entry.cells[&(dtype.clone(), "cpu", Mode::Forward)];
                assert!(
                    counts.reference_gap > 0,
                    "{family} {dtype} retains its gaps"
                );
                assert_eq!(counts.supported > 0, family == "scatter");
            }

            if matches!(
                dtype.as_str(),
                "f16" | "bf16" | "f32" | "f64" | "c64" | "c128"
            ) {
                assert_eq!(
                    entry.cpu(dtype, Mode::Vjp),
                    Status::Supported,
                    "{family} {dtype} VJP"
                );
            }
        }
    }
}

#[test]
fn scatter_add_i64_declaration_is_no_longer_hidden_by_an_override() {
    let declared = |name: &str| {
        let mut planted = fact(name, true);
        planted.dtypes = Some(vec!["f32".to_string(), "i64".to_string()]);
        let ledger = SupportLedger::assemble(
            &[row(name, 0, ObligationKind::SupportedDomain)],
            CatalogFacts::new(
                vec![planted],
                ["f32", "bool", "i64"].map(str::to_string).to_vec(),
                vec!["cpu".to_string()],
            ),
            (&[planted_row()], &workspace_root()),
        );
        ledger.grid.entries[name].cpu("i64", Mode::Forward)
    };

    assert_eq!(declared("scatter_add"), Status::DeclaredUnvalidated);
    assert_eq!(declared("planted_two_dtype"), Status::DeclaredUnvalidated);
}

#[test]
fn detached_rules_declare_no_vjp_cell_and_active_rules_keep_theirs() {
    let ledger = current();

    // Registered rule with no edges: the operation is detached, so there is no derivative.
    let detached = [
        "eq", "ne", "lt", "le", "gt", "ge", "isnan", "isinf", "isfinite", "all", "any", "argmin",
        "argmax",
    ];
    for name in detached {
        let fact = ledger.facts.operation(name).expect("registered");
        assert!(fact.derivative_rule, "{name} registers a rule");
        assert!(!fact.derivative_edges, "{name} rule records no edge");
        let entry = &ledger.grid.entries[name];
        assert!(
            entry.cells.keys().all(|key| key.2 != Mode::Vjp),
            "{name} has no VJP cell"
        );
    }

    // Active rules keep both facts and their F32 VJP cell; cast's is supported by the typed
    // F32-source gradient scenarios, its F64 cell by the F64-source ones
    // and its F16 cell by the F16-source ones, unlike a detached
    // rule's absent cell.
    for name in ["add", "mul", "sum", "cast"] {
        let fact = ledger.facts.operation(name).expect("registered");
        assert!(fact.derivative_rule && fact.derivative_edges, "{name}");
        let status = ledger.grid.entries[name].cpu("f32", Mode::Vjp);
        assert_eq!(status, Status::Supported, "{name} f32 vjp");
    }

    assert_eq!(
        ledger.grid.entries["cast"].cpu("f64", Mode::Vjp),
        Status::Supported
    );
    // The F16-source forward cell is supported by the shipped F16 rows.
    assert_eq!(
        ledger.grid.entries["cast"].cpu("f16", Mode::Forward),
        Status::Supported
    );
    assert_eq!(
        ledger.grid.entries["cast"].cpu("f16", Mode::Vjp),
        Status::Supported
    );
    // The BF16-source forward cell is supported by the shipped BF16 rows.
    assert_eq!(
        ledger.grid.entries["cast"].cpu("bf16", Mode::Forward),
        Status::Supported
    );
    assert_eq!(
        ledger.grid.entries["cast"].cpu("bf16", Mode::Vjp),
        Status::Supported
    );
    // The C64-source forward cell is supported by the shipped C64 rows and its VJP
    // cell by the shipped C64-source gradient scenarios.
    assert_eq!(
        ledger.grid.entries["cast"].cpu("c64", Mode::Forward),
        Status::Supported
    );
    assert_eq!(
        ledger.grid.entries["cast"].cpu("c64", Mode::Vjp),
        Status::Supported
    );
    // The C128-source forward cell is supported by the shipped C128 rows and its
    // VJP cell by the shipped C128-source gradient scenarios.
    assert_eq!(
        ledger.grid.entries["cast"].cpu("c128", Mode::Forward),
        Status::Supported
    );
    assert_eq!(
        ledger.grid.entries["cast"].cpu("c128", Mode::Vjp),
        Status::Supported
    );

    // The generator keys on the edges: a planted rule with edges declares the VJP cell, one
    // without does not, for the same dtype.
    let declared = |edges: bool| {
        let mut planted = fact("planted", true);
        planted.derivative_edges = edges;
        let ledger = SupportLedger::assemble(
            &[row("planted", 0, ObligationKind::SupportedDomain)],
            CatalogFacts::new(
                vec![planted],
                ["f32", "bool", "i64"].map(str::to_string).to_vec(),
                vec!["cpu".to_string()],
            ),
            (&[planted_row()], &workspace_root()),
        );
        ledger.grid.entries["planted"].cpu("f32", Mode::Vjp)
    };

    assert_eq!(declared(true), Status::DeclaredUnvalidated);
    assert_eq!(declared(false), Status::Unsupported);
}

#[test]
fn directional_casts_carry_their_source_dtype_cells() {
    // A directional cast's ledger rows carry the source dtype, as every `cast` row does: the
    // registry declares `cast_f32_to_f64` at F32 and `cast_f64_to_f32` at F64.
    let ledger = current();
    for (name, source, other) in [
        ("cast_f32_to_f64", "f32", "f64"),
        ("cast_f64_to_f32", "f64", "f32"),
    ] {
        let registered = ledger.facts.operation(name).expect("registered");
        assert_eq!(
            registered.dtypes.as_deref(),
            Some(&[source.to_string()][..])
        );
        let entry = &ledger.grid.entries[name];
        assert_eq!(
            entry.cpu(source, Mode::Forward),
            Status::Supported,
            "{name}"
        );
        assert_eq!(entry.cpu(source, Mode::Vjp), Status::Supported, "{name}");
        // The result dtype is not a cell: no row and no declaration names it.
        assert_eq!(
            entry.cpu(other, Mode::Forward),
            Status::Unsupported,
            "{name}"
        );
        assert_eq!(entry.cpu(other, Mode::Vjp), Status::Unsupported, "{name}");

        let cells: Vec<&str> = entry.cells.keys().map(|key| key.0.as_str()).collect();
        assert_eq!(cells, [source, source], "{name}: forward and VJP only");
    }
}

#[test]
fn copy_f64_materializer_identity_remains_distinct_from_public_copy() {
    // The internal materializer keeps its F64 declaration; public-copy composition rows
    // aggregate under copy_host without broadening the F32/F64 kernel declarations.
    let ledger = current();
    let registered = ledger.facts.operation("copy_f64").expect("registered");
    assert_eq!(registered.dtypes.as_deref(), Some(&["f64".to_string()][..]));
    let entry = &ledger.grid.entries["copy_f64"];
    assert_eq!(entry.cpu("f64", Mode::Forward), Status::Supported);
    assert_eq!(entry.cpu("f64", Mode::Vjp), Status::Supported);

    let cells: Vec<&str> = entry.cells.keys().map(|key| key.0.as_str()).collect();
    assert_eq!(cells, ["f64", "f64"], "forward and VJP only");

    for name in ["copy", "copy_"] {
        if let Some(entry) = ledger.grid.entries.get(name) {
            assert_eq!(entry.cpu("f64", Mode::Vjp), Status::Unsupported, "{name}");
        }
    }
}

#[test]
fn copy_host_half_cells_include_materializer_and_public_copy() {
    // Existing materializer obligations remain beside the destination-aware public-copy rows.
    let ledger = current();
    let entry = &ledger.grid.entries["copy_host"];
    for dtype in ["f16", "bf16"] {
        for mode in [Mode::Forward, Mode::Vjp] {
            assert_eq!(entry.cpu(dtype, mode), Status::Supported, "{dtype}");
        }
    }
    for name in ["copy", "copy_"] {
        if let Some(entry) = ledger.grid.entries.get(name) {
            for dtype in ["f16", "bf16"] {
                assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported, "{name}");
            }
        }
    }
}

#[test]
fn copy_host_complex_cells_include_materializer_and_public_copy() {
    // Complex materializers and public-copy compositions retain separate scenario names.
    let ledger = current();
    let entry = &ledger.grid.entries["copy_host"];
    for dtype in ["c64", "c128"] {
        for mode in [Mode::Forward, Mode::Vjp] {
            assert_eq!(entry.cpu(dtype, mode), Status::Supported, "{dtype}");
        }
    }
    for name in ["copy", "copy_"] {
        if let Some(entry) = ledger.grid.entries.get(name) {
            for dtype in ["c64", "c128"] {
                assert_eq!(
                    entry.cpu(dtype, Mode::Forward),
                    Status::Unsupported,
                    "{name}"
                );
            }
        }
    }
}

#[test]
fn complex_silu_refuses_to_record_and_its_vjp_cells_are_unsupported() {
    use train_station::{C64, C128, ErrorKind, Tensor};

    assert_eq!(NO_VJP_CELLS, [("silu", &["c64", "c128"][..])]);
    let narrow = Tensor::from_iter([C64::new(0.5, -0.25), C64::new(1.0, 2.0)], &[2]).unwrap();
    let wide = Tensor::from_iter([C128::new(0.5, -0.25), C128::new(1.0, 2.0)], &[2]).unwrap();

    for (input, dtype) in [(narrow, "c64"), (wide, "c128")] {
        let tracked = input.requires_grad(true).unwrap();
        let error = tracked.silu().expect_err(dtype);
        assert_eq!(error.kind(), ErrorKind::Gradient, "{dtype}");
    }

    let ledger = current();
    let entry = ledger.grid.entries.get("silu").expect("silu entry");
    for dtype in ["c64", "c128"] {
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::Supported,
            "{dtype}"
        );
        assert_eq!(entry.cpu(dtype, Mode::Vjp), Status::Unsupported, "{dtype}");
    }

    assert_eq!(entry.cpu("f32", Mode::Vjp), Status::Supported);
}

#[test]
fn the_shipping_ledger_meets_the_parity_rule_and_its_faults_are_caught() {
    use crate::support_ledger::parity::findings;

    let ledger = current();
    assert!(
        ledger.parity_findings().is_empty(),
        "{:?}",
        ledger.parity_findings()
    );

    let mut missing = ledger.grid.clone();
    missing.entries.get_mut("add").unwrap().cells.remove(&(
        "f32".to_string(),
        "cpu",
        crate::support_ledger::grid::Mode::Forward,
    ));

    assert!(
        findings(&missing, &ledger.facts).iter().any(|finding| {
            finding.operation == "add" && finding.dtype.as_deref() == Some("f32")
        })
    );
}

#[test]
fn public_copy_composition_covers_every_dtype_without_expanding_f32_kernel() {
    let ledger = current();
    let entry = &ledger.grid.entries["copy_host"];
    assert!(entry.families.iter().any(|family| family == "copy_public"));

    for dtype in ["f32", "f64", "f16", "bf16", "c64", "c128"] {
        for mode in [Mode::Forward, Mode::Vjp] {
            assert_eq!(
                entry.cpu(dtype, mode),
                Status::Supported,
                "{dtype}/{mode:?}"
            );
        }
    }

    for dtype in ["bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"] {
        assert_eq!(
            entry.cpu(dtype, Mode::Forward),
            Status::Supported,
            "{dtype}"
        );
    }

    assert_eq!(
        ledger
            .facts
            .operation("copy_f32")
            .unwrap()
            .dtypes
            .as_deref(),
        Some(&["f32".to_string()][..])
    );
}
