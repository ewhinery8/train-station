//! CPU bandwidth limits from the mounted v1 CPU and v2 unified hierarchies.

use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::runtime::hardware::CpuQuota;

pub(super) fn read_quota() -> CpuQuota {
    let Ok(cgroups) = fs::read_to_string("/proc/self/cgroup") else {
        return CpuQuota::unknown();
    };
    let Ok(mounts) = fs::read_to_string("/proc/self/mountinfo") else {
        return CpuQuota::unknown();
    };
    read_quota_with(&cgroups, &mounts, |path| fs::read_to_string(path).ok())
}

pub(super) fn read_quota_with(
    cgroups: &str,
    mounts: &str,
    mut read: impl FnMut(&Path) -> Option<String>,
) -> CpuQuota {
    let mut effective = CpuQuota::unknown();

    for mount in mounts.lines() {
        let Some((fields, filesystem)) = mount.split_once(" - ") else {
            continue;
        };

        let mut filesystem = filesystem.split_whitespace();
        let unified = match filesystem.next() {
            Some("cgroup2") => true,
            Some("cgroup") => {
                let options = filesystem.nth(1).unwrap_or_default();
                if !options.split(',').any(|controller| controller == "cpu") {
                    continue;
                }
                false
            }
            _ => continue,
        };

        let Some(relative) = membership(cgroups, unified) else {
            continue;
        };

        let mut fields = fields.split_whitespace();
        let Some(root) = fields.nth(3) else {
            continue;
        };
        let Some(mountpoint) = fields.next() else {
            continue;
        };

        let root = unescape_path(root);
        let mountpoint = unescape_path(mountpoint);
        let Ok(relative) = Path::new(relative).strip_prefix(root) else {
            continue;
        };

        if relative
            .components()
            .any(|part| part == Component::ParentDir)
        {
            continue;
        }

        let mut directory = mountpoint.join(relative);
        for _ in 0..64 {
            let quota = if unified {
                read(&directory.join("cpu.max"))
                    .map(|text| parse_cpu_max(&text))
                    .unwrap_or_else(CpuQuota::unknown)
            } else {
                let quota = read(&directory.join("cpu.cfs_quota_us"));
                let period = read(&directory.join("cpu.cfs_period_us"));
                parse_cpu_bandwidth(quota.as_deref(), period.as_deref())
            };

            effective = effective.tighter(quota);
            if directory == mountpoint || !directory.pop() {
                break;
            }
        }
    }

    effective
}

fn membership(cgroups: &str, unified: bool) -> Option<&str> {
    cgroups.lines().find_map(|line| {
        let mut fields = line.splitn(3, ':');
        let hierarchy = fields.next()?;
        let controllers = fields.next()?;
        let path = fields.next()?;
        let matches = if unified {
            hierarchy == "0" && controllers.is_empty()
        } else {
            controllers.split(',').any(|controller| controller == "cpu")
        };
        matches.then_some(path)
    })
}

fn unescape_path(text: &str) -> PathBuf {
    PathBuf::from(
        text.replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\012", "\n")
            .replace("\\134", "\\"),
    )
}

fn parse_cpu_bandwidth(quota: Option<&str>, period: Option<&str>) -> CpuQuota {
    let Some(period) = period.and_then(|text| text.trim().parse::<u64>().ok()) else {
        return CpuQuota::unknown();
    };

    if period == 0 {
        return CpuQuota::unknown();
    }

    match quota.and_then(|text| text.trim().parse::<i64>().ok()) {
        Some(quota) if quota < 0 => CpuQuota::unlimited(Some(period)),
        Some(quota) if quota > 0 => CpuQuota::limited(quota as u64, Some(period)),
        _ => CpuQuota::unknown(),
    }
}

pub(super) fn parse_cpu_max(text: &str) -> CpuQuota {
    let mut parts = text.split_whitespace();
    let Some(max) = parts.next() else {
        return CpuQuota::unknown();
    };

    let period = parts.next().and_then(|item| item.parse().ok());
    if max.eq_ignore_ascii_case("max") {
        return CpuQuota::unlimited(period);
    }

    match max.parse() {
        Ok(max_micros) => CpuQuota::limited(max_micros, period),
        Err(_) => CpuQuota::unknown(),
    }
}
