//! Deterministic pretty printer: a node stays on one line when its compact form is short.

use crate::ValidationError;
use crate::report::{JsonValue, write_json};

/// Pretty-prints `value`: a node stays on one line when its compact form is short.
pub fn pretty(value: &JsonValue) -> Result<String, ValidationError> {
    let mut out = String::new();
    write_node(value, 0, &mut out)?;
    out.push('\n');
    Ok(out)
}

fn compact(value: &JsonValue) -> Result<String, ValidationError> {
    let mut bytes = Vec::new();
    write_json(value, &mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn write_node(value: &JsonValue, depth: usize, out: &mut String) -> Result<(), ValidationError> {
    let flat = compact(value)?;

    if flat.len() <= 120 || !matches!(value, JsonValue::Array(_) | JsonValue::Object(_)) {
        out.push_str(&flat);
        return Ok(());
    }

    let pad = "  ".repeat(depth + 1);
    match value {
        JsonValue::Array(items) => {
            out.push_str("[\n");

            for (index, item) in items.iter().enumerate() {
                out.push_str(&pad);
                write_node(item, depth + 1, out)?;
                out.push_str(if index + 1 < items.len() { ",\n" } else { "\n" });
            }

            out.push_str(&"  ".repeat(depth));
            out.push(']');
        }
        JsonValue::Object(object) => {
            out.push_str("{\n");
            let fields = object.fields();
            for (index, (key, item)) in fields.iter().enumerate() {
                out.push_str(&pad);
                out.push_str(&compact(&JsonValue::String(key.clone()))?);
                out.push_str(": ");
                write_node(item, depth + 1, out)?;
                out.push_str(if index + 1 < fields.len() {
                    ",\n"
                } else {
                    "\n"
                });
            }

            out.push_str(&"  ".repeat(depth));
            out.push('}');
        }
        _ => {}
    }

    Ok(())
}
