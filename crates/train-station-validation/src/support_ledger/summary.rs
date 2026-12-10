//! Human-readable summary, generated from the parsed JSON ledger and nothing else.

use std::fmt::Write;

use crate::report::JsonValue;

static NULL: JsonValue = JsonValue::Null;

fn get<'a>(value: &'a JsonValue, key: &str) -> &'a JsonValue {
    value
        .as_object()
        .and_then(|object| object.get(key))
        .unwrap_or(&NULL)
}

fn items(value: &JsonValue) -> &[JsonValue] {
    value.as_array().unwrap_or(&[])
}

fn str_of(value: &JsonValue) -> &str {
    value.as_str().unwrap_or("")
}

fn int_of(value: &JsonValue) -> i64 {
    value.as_number().and_then(|n| n.as_integer()).unwrap_or(0)
}

fn names(value: &JsonValue) -> String {
    items(value)
        .iter()
        .map(str_of)
        .collect::<Vec<_>>()
        .join(", ")
}

fn letter(status: &str) -> char {
    match status {
        "supported" => 'S',
        "workspace-divergence" => 'W',
        "reference-gap" => 'R',
        "future-gap" => 'G',
        "hardware-deferred" => 'H',
        "declared-unvalidated" => 'D',
        _ => '-',
    }
}

/// Renders the summary document for a parsed ledger.
pub fn render(ledger: &JsonValue) -> String {
    let mut out = String::new();
    header(&mut out, ledger);
    required_tier(&mut out, ledger);
    compositions(&mut out, ledger);
    tiers_and_devices(&mut out, ledger);
    matrix(&mut out, ledger);
    other_entries(&mut out, ledger);
    footer(&mut out, ledger);
    out
}

fn header(out: &mut String, ledger: &JsonValue) {
    let release = get(ledger, "release");
    let blocking = items(get(ledger, "blocking"));
    let _ = writeln!(
        out,
        "# Support ledger\n\n\
         Generated from [`support-ledger.json`](support-ledger.json) (schema \
         [`support-ledger.schema.json`](support-ledger.schema.json), version {}) by \
         `train-station-validate ledger`. Do not edit by hand: a test fails when this file or the \
         JSON differs from the generator's output.\n\n\
         Regenerate with `cargo run --release -p train-station-validation --bin \
         train-station-validate -- ledger`; add `--check` to \
         compare without writing, and `--require-complete` for the coverage gate (non-zero exit \
         for missing seed witnesses, composition or parity findings, or unclassified entries).\n\n\
         ## Ledger coverage verdict: {}\n\n\
         {} composition and parity blocking findings and {} unclassified operations. \
         Required composition cells and every in-scope CPU dtype/forward/VJP cell are checked. \
         Parity blockers are listed under Limitations. Hardware-deferred evidence is never a pass.\n\n\
         This verdict classifies obligations; it does not execute them or certify delivered parity. \
         Native compatibility, independent accuracy, configuration invariance and mutation/failure \
         results require their own validation reports.\n",
        str_of(get(ledger, "schema_version")),
        str_of(get(release, "verdict")).to_uppercase(),
        int_of(get(release, "blocking_findings")),
        int_of(get(release, "unclassified_operations")),
    );

    if blocking.is_empty() {
        let _ = writeln!(
            out,
            "No required composition path is missing from the ledger.\n"
        );
        return;
    }

    let _ = writeln!(
        out,
        "| Row | Primitive | Dtype | Mode | Reason |\n|---|---|---|---|---|"
    );

    for finding in blocking {
        let cell = |key: &str| match get(finding, key).as_str() {
            Some(text) => text.to_string(),
            None => "-".to_string(),
        };
        let _ = writeln!(
            out,
            "| {} | `{}` | {} | {} | {} |",
            int_of(get(finding, "row")),
            str_of(get(finding, "primitive")),
            cell("dtype"),
            cell("mode"),
            str_of(get(finding, "reason")),
        );
    }
    out.push('\n');
}

fn required_tier(out: &mut String, ledger: &JsonValue) {
    let _ = writeln!(
        out,
        "## Required tier on the CPU\n\n\
         Operations are the registered catalog operations that have ledger rows.\n\n\
         | Dtype | Declared or validated | Forward supported | VJP supported |\n|---|---|---|---|"
    );

    for tier in items(get(ledger, "required_tier_coverage")) {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            str_of(get(tier, "dtype")),
            int_of(get(tier, "operations_declared_or_validated")),
            int_of(get(tier, "forward_supported")),
            int_of(get(tier, "vjp_supported")),
        );
    }
    out.push('\n');
}

fn compositions(out: &mut String, ledger: &JsonValue) {
    let _ = writeln!(
        out,
        "## Composition rows\n\n\
         An independently written specification of the 17 rows of the composition matrix (not derived \
         from the generated rows) names each row's primitives, the cells it needs and the \
         recipes and tests that exercise it. Each primitive is checked against the catalog and \
         the ledger. `satisfied` checks declarations and file presence, not executed composition \
         acceptance or all-dtype parity. An alternative is an optional route (for example a stateless fused \
         operation); only required primitives block.\n\n\
         | Row | Capability | Steps | Status | Required primitives | Blocking |\n|---|---|---|---|---|---|"
    );

    let rows = items(get(ledger, "compositions"));

    for row in rows {
        let primitives = items(get(row, "primitives"));
        let required = primitives
            .iter()
            .filter(|item| get(item, "required").as_bool() == Some(true))
            .count();
        let blocking = primitives
            .iter()
            .filter(|item| str_of(get(item, "status")) == "blocking")
            .count()
            + items(get(row, "missing_paths")).len();

        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} | {} |",
            int_of(get(row, "row")),
            str_of(get(row, "name")),
            str_of(get(row, "steps")),
            str_of(get(row, "status")),
            required,
            blocking,
        );
    }

    out.push('\n');
    for row in rows {
        let _ = writeln!(
            out,
            "### Row {}: {}\n\nRecipes: {}. Tests: {}.\n",
            int_of(get(row, "row")),
            str_of(get(row, "name")),
            paths(get(row, "recipes")),
            paths(get(row, "tests")),
        );
        let _ = writeln!(
            out,
            "| Primitive | Kind | Needs | Status | Detail |\n|---|---|---|---|---|"
        );

        for primitive in items(get(row, "primitives")) {
            let needs: Vec<String> = items(get(primitive, "needs"))
                .iter()
                .map(|need| {
                    format!(
                        "{} {} {}",
                        str_of(get(need, "dtype")),
                        str_of(get(need, "mode")),
                        letter(str_of(get(need, "status")))
                    )
                })
                .collect();

            let mut detail = Vec::new();
            for part in [get(primitive, "failure"), get(primitive, "note")] {
                if !str_of(part).is_empty() {
                    detail.push(str_of(part).to_string());
                }
            }

            let evidence = paths(get(primitive, "evidence"));
            if !evidence.is_empty() {
                detail.push(format!("evidence {evidence}"));
            }

            let _ = writeln!(
                out,
                "| `{}` | {} | {} | {} | {} |",
                str_of(get(primitive, "name")),
                str_of(get(primitive, "kind")),
                needs.join("; "),
                str_of(get(primitive, "status")),
                detail.join("; "),
            );
        }

        out.push('\n');
    }
}

fn paths(value: &JsonValue) -> String {
    items(value)
        .iter()
        .map(|path| format!("`{}`", str_of(path)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn tiers_and_devices(out: &mut String, ledger: &JsonValue) {
    let _ = writeln!(out, "## Optional tiers and devices\n");

    for tier in items(get(ledger, "optional_tiers")) {
        let _ = writeln!(
            out,
            "- **{}** (steps {}): {}",
            str_of(get(tier, "name")),
            str_of(get(tier, "steps")),
            str_of(get(tier, "statement")),
        );

        for coverage in items(get(tier, "coverage")) {
            let _ = writeln!(
                out,
                "  - `{}` forward: {}; VJP: {}",
                str_of(get(coverage, "dtype")),
                or_none(names(get(coverage, "forward"))),
                or_none(names(get(coverage, "vjp"))),
            );
        }
    }

    out.push('\n');

    for device in items(get(ledger, "devices")) {
        let _ = writeln!(
            out,
            "- **{}** ({}; in the core catalog: {}; supported cells: {}; hardware-deferred cells: {}): {}",
            str_of(get(device, "name")),
            str_of(get(device, "tier")),
            get(device, "in_core_catalog").as_bool().unwrap_or(false),
            int_of(get(device, "supported_cells")),
            int_of(get(device, "hardware_deferred_cells")),
            str_of(get(device, "statement")),
        );
    }

    out.push('\n');
}

fn or_none(text: String) -> String {
    if text.is_empty() {
        "none".to_string()
    } else {
        text
    }
}

const MATRIX_COLUMNS: [&str; 8] = ["f32", "bool", "i64", "f64", "f16", "bf16", "c64", "c128"];
const WIDE_INTEGERS: [&str; 9] = [
    "i8", "u8", "i16", "u16", "i32", "u32", "u64", "i128", "u128",
];

fn cell_letter(operation: &JsonValue, (dtype, device): (&str, &str), mode: &str) -> char {
    items(get(operation, "cells"))
        .iter()
        .find(|cell| {
            str_of(get(cell, "dtype")) == dtype
                && str_of(get(cell, "device")) == device
                && str_of(get(cell, "mode")) == mode
        })
        .map_or('-', |cell| letter(str_of(get(cell, "status"))))
}

fn pair(operation: &JsonValue, dtype: &str, device: &str) -> String {
    format!(
        "{}/{}",
        cell_letter(operation, (dtype, device), "forward"),
        cell_letter(operation, (dtype, device), "vjp")
    )
}

fn matrix(out: &mut String, ledger: &JsonValue) {
    let _ = writeln!(
        out,
        "## Operation matrix\n\n\
         Each cell is `forward/VJP` on the CPU. `S` supported, `W` workspace divergence, \
         `R` reference gap, `G` future gap, `H` hardware-deferred, `D` declared by the registry \
         with no ledger row, `-` unsupported. `ints` is the nine wide integers i8 to u128 \
         (`mixed` when they differ). `cuda f32` is the optional provider.\n"
    );

    let mut header = String::from("| Operation |");
    let mut rule = String::from("|---|");

    for column in MATRIX_COLUMNS {
        let _ = write!(header, " {column} |");
        rule.push_str("---|");
    }

    header.push_str(" ints | cuda f32 |");
    rule.push_str("---|---|");
    let _ = writeln!(out, "{header}\n{rule}");

    for operation in items(get(ledger, "operations")) {
        if str_of(get(operation, "kind")) != "operation" {
            continue;
        }

        let mut line = format!("| `{}` |", str_of(get(operation, "name")));

        for column in MATRIX_COLUMNS {
            let _ = write!(line, " {} |", pair(operation, column, "cpu"));
        }

        let wide: Vec<String> = WIDE_INTEGERS
            .iter()
            .map(|dtype| pair(operation, dtype, "cpu"))
            .collect();

        let ints = if wide.iter().all(|cell| *cell == wide[0]) {
            wide[0].clone()
        } else {
            "mixed".to_string()
        };

        let _ = writeln!(line, " {ints} | {} |", pair(operation, "f32", "cuda"));
        out.push_str(&line);
    }

    out.push('\n');
}

fn other_entries(out: &mut String, ledger: &JsonValue) {
    let _ = writeln!(
        out,
        "## Ledger-only paths\n\nViews, composites and recorded gaps with ledger rows and no registered operation of their own.\n"
    );
    let _ = writeln!(out, "| Name | Cells (dtype mode status) |\n|---|---|");

    for entry in items(get(ledger, "operations")) {
        if str_of(get(entry, "kind")) != "ledger_only" {
            continue;
        }

        let cells: Vec<String> = items(get(entry, "cells"))
            .iter()
            .map(|cell| {
                format!(
                    "{} {} {}",
                    str_of(get(cell, "dtype")),
                    str_of(get(cell, "mode")),
                    letter(str_of(get(cell, "status")))
                )
            })
            .collect();

        let _ = writeln!(
            out,
            "| `{}` | {} |",
            str_of(get(entry, "name")),
            cells.join("; ")
        );
    }

    let _ = writeln!(
        out,
        "\n## Internal operations\n\nRegistered support operations covered by another operation's rows.\n"
    );
    let _ = writeln!(out, "| Operation | Covered by |\n|---|---|");

    for entry in items(get(ledger, "operations")) {
        if str_of(get(entry, "kind")) == "internal" {
            let _ = writeln!(
                out,
                "| `{}` | `{}` |",
                str_of(get(entry, "name")),
                str_of(get(entry, "covered_by"))
            );
        }
    }

    let _ = writeln!(
        out,
        "\n## Unclassified operations\n\nRegistered operations with no ledger family and no internal-cover entry; never counted as supported: {}.\n",
        or_none(names(get(ledger, "unclassified_operations")))
    );

    let dtypes = names(get(ledger, "unclassified_dtypes"));
    let _ = writeln!(
        out,
        "Catalog dtypes outside the tier table: {}.\n",
        or_none(dtypes)
    );
}

fn footer(out: &mut String, ledger: &JsonValue) {
    let counts = get(ledger, "counts");
    let _ = writeln!(out, "## Counts\n");

    if let Some(object) = counts.as_object() {
        for (key, value) in object.fields() {
            if value.as_number().is_some() {
                let _ = writeln!(out, "- {key}: {}", int_of(value));
            }
        }
    }

    let _ = writeln!(
        out,
        "\nOperation grid cells by status (operation x catalog dtype x device x forward/VJP):\n"
    );
    if let Some(object) = get(counts, "operation_grid_cells_by_status").as_object() {
        for (key, value) in object.fields() {
            let _ = writeln!(out, "- {key}: {}", int_of(value));
        }
    }

    let _ = writeln!(out, "\n## Limitations\n");
    for limitation in items(get(ledger, "limitations")) {
        let _ = writeln!(out, "- {}", str_of(limitation));
    }
}
