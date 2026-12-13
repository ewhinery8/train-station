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

/// `a, b and c`.
fn listing(names: &[String]) -> String {
    match names {
        [] => String::new(),
        [one] => one.clone(),
        [head @ .., last] => format!("{} and {last}", head.join(", ")),
    }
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

/// Statuses a user can call: the operation runs and its result is checked.
const AVAILABLE: [&str; 3] = ["supported", "workspace-divergence", "reference-gap"];

/// Statuses the dtype table notes, with their wording for one and for several operations.
const NOTED: [(&str, &str, &str); 4] = [
    (
        "workspace-divergence",
        "differs from LibTorch by design",
        "differ from LibTorch by design",
    ),
    (
        "reference-gap",
        "has no LibTorch reference",
        "have no LibTorch reference",
    ),
    (
        "declared-unvalidated",
        "accepted, not validated",
        "accepted, not validated",
    ),
    ("future-gap", "has work remaining", "have work remaining"),
];

/// Generated prose wraps at the width of the hand-written guides.
const WIDTH: usize = 100;

/// `text` wrapped at [`WIDTH`]: the first line starts with `first`, later lines with `rest`.
fn wrap(text: &str, (first, rest): (&str, &str)) -> String {
    let mut out = String::from(first);
    let mut line = first.len();

    for (index, word) in text.split_whitespace().enumerate() {
        if index > 0 && line + 1 + word.len() > WIDTH {
            out.push('\n');
            out.push_str(rest);
            line = rest.len();
        } else if index > 0 {
            out.push(' ');
            line += 1;
        }
        out.push_str(word);
        line += word.len();
    }

    out.push('\n');
    out
}

/// Renders the summary document for a parsed ledger.
pub fn render(ledger: &JsonValue) -> String {
    let groups = dtype_groups(ledger);
    let mut out = String::new();

    header(&mut out);
    at_a_glance(&mut out, ledger);
    dtypes(&mut out, ledger, &groups);
    building_blocks(&mut out, ledger);
    differences(&mut out, ledger);
    cuda(&mut out, ledger);
    open_gaps(&mut out, ledger);
    matrix(&mut out, ledger, &groups);

    while out.ends_with("\n\n") {
        out.pop();
    }
    out
}

fn operations(ledger: &JsonValue) -> impl Iterator<Item = &JsonValue> {
    items(get(ledger, "operations"))
        .iter()
        .filter(|entry| str_of(get(entry, "kind")) == "operation")
}

fn header(out: &mut String) {
    out.push_str("# Support ledger\n\n");
    out.push_str(&wrap(
        "What Train Station supports: every operation, by dtype and by forward pass or gradient \
         (VJP), on the CPU, plus the optional CUDA provider. `train-station-validate ledger` \
         generates this page and [`support-ledger.json`](support-ledger.json) \
         ([schema](support-ledger.schema.json)) from the operation registry and the validation \
         catalog, and CI fails when they are out of date with the code. Do not edit them by \
         hand; regenerate them with the command below, or add `--check` to compare without \
         writing.",
        ("", ""),
    ));
    out.push_str(
        "\n```sh\n\
         cargo run --profile examples -p train-station-validation --bin train-station-validate \
         -- ledger\n\
         ```\n\n",
    );
}

fn at_a_glance(out: &mut String, ledger: &JsonValue) {
    let operation_count = operations(ledger).count();

    let gradients: Vec<String> = items(get(ledger, "dtype_coverage"))
        .iter()
        .filter(|coverage| available(get(coverage, "vjp")) > 0)
        .map(|coverage| str_of(get(coverage, "dtype")).to_string())
        .collect();

    let rows = items(get(ledger, "compositions"));
    let satisfied = rows
        .iter()
        .filter(|row| str_of(get(row, "status")) == "satisfied")
        .count();

    let gaps = int_of(get(get(ledger, "release"), "blocking_findings"));
    let gaps = if gaps == 0 {
        "None".to_string()
    } else {
        format!("{gaps} ([list](#open-gaps))")
    };

    let _ = write!(
        out,
        "## At a glance\n\n\
         | | |\n|---|---|\n\
         | Operations | {operation_count} on the CPU ([matrix](#operation-matrix)) |\n\
         | Dtypes | {}; gradients on {} ([by dtype](#dtypes)) |\n\
         | Model building blocks | {satisfied} of {} supported ([table](#model-building-blocks)) |\n\
         | Differences from PyTorch | {} ([list](#differences-from-pytorch)) |\n\
         | GPU | Optional CUDA provider{} ([details](#optional-cuda-provider)) |\n\
         | Open gaps | {gaps} |\n\n",
        items(get(ledger, "dtypes")).len(),
        listing(&gradients),
        rows.len(),
        items(get(ledger, "limitations")).len(),
        match cuda_operations(ledger).as_slice() {
            [] => String::new(),
            names => format!(": F32 {}", listing(names)),
        },
    );
}

/// Operations that have a CUDA cell.
fn cuda_operations(ledger: &JsonValue) -> Vec<String> {
    operations(ledger)
        .filter(|entry| {
            items(get(entry, "cells"))
                .iter()
                .any(|cell| str_of(get(cell, "device")) == "cuda")
        })
        .map(|entry| format!("`{}`", str_of(get(entry, "name"))))
        .collect()
}

/// Operations available in one mode: a `dtype_coverage` status object.
fn available(by_status: &JsonValue) -> i64 {
    AVAILABLE
        .iter()
        .map(|status| int_of(get(by_status, status)))
        .sum()
}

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

/// Adjacent dtypes, in `dtype_coverage` order, whose CPU cells are identical for every operation.
fn dtype_groups(ledger: &JsonValue) -> Vec<Vec<String>> {
    let signature = |dtype: &str| -> Vec<String> {
        operations(ledger)
            .map(|entry| pair(entry, dtype, "cpu"))
            .collect()
    };

    let mut groups: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    for coverage in items(get(ledger, "dtype_coverage")) {
        let dtype = str_of(get(coverage, "dtype")).to_string();
        let cells = signature(&dtype);

        match groups.last_mut() {
            Some((names, last)) if *last == cells => names.push(dtype),
            _ => groups.push((vec![dtype], cells)),
        }
    }

    groups.into_iter().map(|(names, _)| names).collect()
}

fn dtypes(out: &mut String, ledger: &JsonValue, groups: &[Vec<String>]) {
    out.push_str("## Dtypes\n\n");
    out.push_str(&wrap(
        &format!(
            "Operations each dtype supports on the CPU, out of {}, for the forward pass and with \
             gradients. Each operation supports the dtypes PyTorch 2.14 supports for it on the \
             CPU, within these 17. Dtypes on one row behave identically; the counts include the \
             cells the notes list.",
            operations(ledger).count()
        ),
        ("", ""),
    ));
    out.push_str("\n| Dtype | Forward | Gradients | Notes |\n|---|---|---|---|\n");

    let coverage = items(get(ledger, "dtype_coverage"));
    for group in groups {
        let Some(first) = coverage
            .iter()
            .find(|item| str_of(get(item, "dtype")) == group[0])
        else {
            continue;
        };
        let (forward, vjp) = (get(first, "forward"), get(first, "vjp"));

        let notes: Vec<String> = NOTED
            .iter()
            .filter_map(|(status, one, several)| {
                let count = int_of(get(forward, status)) + int_of(get(vjp, status));
                let wording = if count == 1 { one } else { several };
                (count > 0).then(|| format!("{count} {wording} ({})", letter(status)))
            })
            .collect();

        let _ = writeln!(
            out,
            "| {} | {} | {} | {} |",
            group.join(", "),
            available(forward),
            available(vjp),
            notes.join("; "),
        );
    }
    out.push('\n');
}

/// `[stem](../../path)` for each repository path.
fn program_links(paths: &JsonValue) -> String {
    items(paths)
        .iter()
        .map(|path| {
            let path = str_of(path);
            let stem = path
                .rsplit('/')
                .next()
                .and_then(|name| name.split('.').next())
                .unwrap_or(path);
            format!("[`{stem}`](../../{path})")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn building_blocks(out: &mut String, ledger: &JsonValue) {
    out.push_str("## Model building blocks\n\n");
    out.push_str(&wrap(
        "A building block is supported when every operation it needs is supported on f32 (with \
         bool masks and i64 indices) and its example program and tests exist. The ledger checks \
         this from the code and does not run the programs; the JSON lists each block's \
         operations.",
        ("", ""),
    ));
    out.push_str("\n| Building block | Status | Primitives | Example |\n|---|---|---|---|\n");

    for row in items(get(ledger, "compositions")) {
        let primitives = items(get(row, "primitives"));
        let required = primitives
            .iter()
            .filter(|item| get(item, "required").as_bool() == Some(true))
            .count();
        let alternatives: Vec<String> = primitives
            .iter()
            .filter(|item| get(item, "required").as_bool() == Some(false))
            .map(|item| format!("`{}`", str_of(get(item, "name"))))
            .collect();

        let mut needs = required.to_string();
        if !alternatives.is_empty() {
            let _ = write!(needs, " (alternative: {})", alternatives.join(", "));
        }

        let status = match str_of(get(row, "status")) {
            "satisfied" => "Supported",
            _ => "**Blocked** ([gaps](#open-gaps))",
        };

        let _ = writeln!(
            out,
            "| {} | {status} | {needs} | {} |",
            str_of(get(row, "name")),
            program_links(get(row, "recipes")),
        );
    }
    out.push('\n');
}

fn differences(out: &mut String, ledger: &JsonValue) {
    out.push_str("## Differences from PyTorch\n\n");

    for limitation in items(get(ledger, "limitations")) {
        out.push_str(&wrap(str_of(get(limitation, "text")), ("- ", "  ")));
    }
    out.push('\n');
}

fn cuda(out: &mut String, ledger: &JsonValue) {
    let Some(device) = items(get(ledger, "devices"))
        .iter()
        .find(|device| str_of(get(device, "name")) == "cuda")
    else {
        return;
    };

    out.push_str("## Optional CUDA provider\n\n");
    out.push_str(&wrap(
        &format!(
            "{} Setup and limits are in the [CUDA guide](../cuda.md).",
            str_of(get(device, "statement"))
        ),
        ("", ""),
    ));
    out.push('\n');
}

fn open_gaps(out: &mut String, ledger: &JsonValue) {
    let blocking = items(get(ledger, "blocking"));
    let parity = items(get(ledger, "parity_findings"));
    let unclassified = items(get(ledger, "unclassified_operations"));

    if blocking.is_empty() && parity.is_empty() && unclassified.is_empty() {
        return;
    }

    out.push_str(
        "## Open gaps\n\n\
         `ledger --require-complete` fails until these are closed.\n\n\
         | Where | Item | Dtype | Pass | Reason |\n|---|---|---|---|---|\n",
    );

    let cell = |value: &JsonValue| value.as_str().unwrap_or("-").to_string();

    for finding in blocking {
        let _ = writeln!(
            out,
            "| Building block {} | `{}` | {} | {} | {} |",
            int_of(get(finding, "row")),
            str_of(get(finding, "primitive")),
            cell(get(finding, "dtype")),
            cell(get(finding, "mode")),
            str_of(get(finding, "reason")),
        );
    }

    for finding in parity {
        let _ = writeln!(
            out,
            "| Operation | `{}` | {} | {} | {} |",
            str_of(get(finding, "operation")),
            cell(get(finding, "dtype")),
            cell(get(finding, "mode")),
            str_of(get(finding, "reason")),
        );
    }

    for name in unclassified {
        let _ = writeln!(
            out,
            "| Operation | `{}` | - | - | registered but not classified |",
            str_of(name),
        );
    }
    out.push('\n');
}

fn matrix(out: &mut String, ledger: &JsonValue, groups: &[Vec<String>]) {
    let legend: Vec<String> = items(get(ledger, "statuses"))
        .iter()
        .map(|status| {
            format!(
                "`{}` {}",
                str_of(get(status, "letter")),
                str_of(get(status, "label"))
            )
        })
        .collect();

    out.push_str("## Operation matrix\n\n");
    out.push_str(&wrap(
        &format!(
            "Each cell is `forward/gradient` on the CPU: {}. Dtypes in one column behave \
             identically. The JSON also lists views and constructors that have no registered \
             operation.",
            legend.join("; ")
        ),
        ("", ""),
    ));
    out.push('\n');

    let mut header = String::from("| Operation |");
    let mut rule = String::from("|---|");
    for group in groups {
        let _ = write!(header, " {} |", group.join(", "));
        rule.push_str("---|");
    }
    let _ = writeln!(out, "{header} cuda f32 |\n{rule}---|");

    for operation in operations(ledger) {
        let mut line = format!("| `{}` |", str_of(get(operation, "name")));
        for group in groups {
            let _ = write!(line, " {} |", pair(operation, &group[0], "cpu"));
        }
        let _ = writeln!(line, " {} |", pair(operation, "f32", "cuda"));
        out.push_str(&line);
    }
    out.push('\n');
}
