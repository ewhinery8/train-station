//! Linux memory adapter. Other OS counters stay explicitly unavailable.
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::ValidationError;
use crate::report::bundle::io_error;
use crate::report::{JsonNumber, JsonValue};

#[cfg(all(target_os = "linux", target_pointer_width = "64", target_env = "gnu"))]
pub(super) fn high_water() -> Result<u64, String> {
    use std::ffi::{c_int, c_long};
    // Audited LP64 glibc sys/resource.h: two timeval then fourteen signed longs.
    #[repr(C)]
    struct Usage {
        times: [c_long; 4],
        max_rss: c_long,
        rest: [c_long; 13],
    }

    unsafe extern "C" {
        fn getrusage(who: c_int, usage: *mut Usage) -> c_int;
    }
    let mut usage = std::mem::MaybeUninit::<Usage>::uninit();
    // SAFETY: RUSAGE_SELF=0; Usage matches audited LP64 glibc rusage and is writable.
    let result = unsafe { getrusage(0, usage.as_mut_ptr()) };

    if result != 0 {
        return Err(std::io::Error::last_os_error().to_string());
    }

    // SAFETY: successful getrusage initialized every field of this C structure.
    let usage = unsafe { usage.assume_init() };
    u64::try_from(usage.max_rss)
        .ok()
        .and_then(|value| value.checked_mul(1024))
        .ok_or_else(|| "invalid ru_maxrss KiB value".to_string())
}

#[cfg(not(all(target_os = "linux", target_pointer_width = "64", target_env = "gnu")))]
pub(super) fn high_water() -> Result<u64, String> {
    Err("getrusage adapter requires audited Linux LP64 glibc".to_string())
}

pub(super) fn resident() -> Result<u64, String> {
    resident_at("self")
}

fn resident_at(process: &str) -> Result<u64, String> {
    #[cfg(target_os = "linux")]
    {
        let body = std::fs::read_to_string(format!("/proc/{process}/smaps_rollup"))
            .map_err(|error| error.to_string())?;

        let line = body
            .lines()
            .find_map(|line| line.strip_prefix("Rss:"))
            .ok_or_else(|| "smaps_rollup Rss absent".to_string())?;

        let mut words = line.split_whitespace();
        let kib = words.next().and_then(|word| word.parse::<u64>().ok());
        if words.next() != Some("kB") {
            return Err("unexpected Linux RSS unit".to_string());
        }

        kib.and_then(|kib| kib.checked_mul(1024))
            .ok_or_else(|| "invalid RSS size".to_string())
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = process;
        Err("process residency adapter unavailable on this target".to_string())
    }
}

/// Sampler includes its own small process footprint; peaks are lower bounds.
pub(super) struct Sampler {
    stop: Arc<AtomicBool>,
    peak: Arc<AtomicU64>,
    gap: Arc<AtomicU64>,
    thread: std::thread::JoinHandle<Instant>,
}

impl Sampler {
    pub(super) fn start() -> Result<Self, ValidationError> {
        let stop = Arc::new(AtomicBool::new(false));
        let peak = Arc::new(AtomicU64::new(resident().unwrap_or(0)));
        let gap = Arc::new(AtomicU64::new(1));

        let controls = (Arc::clone(&stop), Arc::clone(&peak), Arc::clone(&gap));
        let thread = std::thread::Builder::new()
            .name("memory-observer".into())
            .stack_size(128 * 1024)
            .spawn(move || {
                let mut previous = Instant::now();

                while !controls.0.load(Ordering::Acquire) {
                    if let Ok(bytes) = resident() {
                        controls.1.fetch_max(bytes, Ordering::Relaxed);
                        let now = Instant::now();
                        controls.2.fetch_max(
                            now.duration_since(previous).as_nanos() as u64,
                            Ordering::Relaxed,
                        );
                        previous = now;
                    }

                    std::thread::park_timeout(Duration::from_millis(2));
                }

                previous
            })
            .map_err(io_error)?;

        Ok(Self {
            stop,
            peak,
            gap,
            thread,
        })
    }

    pub(super) fn finish(self) -> (Result<u64, String>, u64) {
        self.stop.store(true, Ordering::Release);
        self.thread.thread().unpark();
        let joined = self.thread.join();

        let peak = self
            .peak
            .load(Ordering::Relaxed)
            .max(resident().unwrap_or(0));

        if let Ok(last_sample) = &joined {
            self.gap
                .fetch_max(last_sample.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }

        let value = if joined.is_err() {
            Err("memory sampler panicked".to_string())
        } else if peak == 0 {
            Err("no process RSS samples available".to_string())
        } else {
            Ok(peak)
        };

        (value, self.gap.load(Ordering::Relaxed))
    }
}

pub(super) fn metric(
    spec: (&str, &str, &str),
    phase: &str,
    value: Result<u64, String>,
) -> Result<JsonValue, ValidationError> {
    let (name, unit, source) = spec;

    let (value, reason, quality) = match value {
        Ok(value) => (
            JsonValue::Number(JsonNumber::integer(i64::try_from(value).map_err(
                |_| io_error(std::io::Error::other("counter out of JSON range")),
            )?)?),
            JsonValue::Null,
            "exact",
        ),
        Err(reason) => (JsonValue::Null, JsonValue::String(reason), "unavailable"),
    };

    JsonValue::pairs(&[
        ("name", JsonValue::String(name.into())),
        ("value", value),
        ("quantity", JsonValue::String("absolute".into())),
        ("unit", JsonValue::String(unit.into())),
        ("source", JsonValue::String(source.into())),
        (
            "scope",
            JsonValue::String(
                "isolated CPU process; attribution fields overlap backing and are not additive"
                    .into(),
            ),
        ),
        ("phase", JsonValue::String(phase.into())),
        ("quality", JsonValue::String(quality.into())),
        ("unavailable_reason", reason),
    ])
}

#[cfg(test)]
mod tests;
