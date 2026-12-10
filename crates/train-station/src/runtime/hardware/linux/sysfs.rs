//! Sysfs file readers for CPU topology, caches and NUMA nodes.

use std::fs;

pub(super) fn read_numa(cpu: u32) -> Option<u32> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}");
    let Ok(entries) = fs::read_dir(path) else {
        return None;
    };

    for entry in entries.flatten() {
        if let Some(id) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.strip_prefix("node"))
            && let Ok(node) = id.parse()
        {
            return Some(node);
        }
    }

    None
}

pub(super) fn read_u32(path: &str) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

pub(super) fn read_cache_size(path: &str) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let text = text.trim();
    let (digits, scale) = text.split_at(
        text.find(|ch: char| !ch.is_ascii_digit())
            .unwrap_or(text.len()),
    );
    let value: u64 = digits.parse().ok()?;

    Some(match scale.trim() {
        "K" | "k" => value.saturating_mul(1024),
        "M" | "m" => value.saturating_mul(1024 * 1024),
        "" => value,
        _ => return None,
    })
}

pub(super) fn read_list(path: &str) -> Vec<u32> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    super::parse_cpu_list(text.trim())
}
