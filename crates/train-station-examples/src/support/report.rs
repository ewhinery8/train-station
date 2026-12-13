//! Locked-stdout summary plus the files written beside it.
use std::fmt;
use std::fs;
use std::io::{StdoutLock, Write};
use std::path::Path;

use crate::ExampleError;

/// Writes `format!`-style text through the report and propagates failure.
#[macro_export]
macro_rules! say {
    ($report:expr, $($arguments:tt)*) => {
        $report.line(format_args!($($arguments)*))?
    };
}

/// One point of a metric series: the completed-update count and the observed value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub step: u64,
    pub value: f32,
}

/// Prints each line once on stdout and keeps it for `summary.txt`; collects the metric series.
pub struct Report {
    out: StdoutLock<'static>,
    summary: String,
    metrics: String,
}

impl Default for Report {
    fn default() -> Self {
        Self::new()
    }
}

impl Report {
    /// Opens the report. A debug build prints one note first: the documented output is the release build's.
    pub fn new() -> Self {
        let mut out = std::io::stdout().lock();
        if cfg!(debug_assertions) {
            // A closed stdout surfaces on the first `line`.
            let _ = writeln!(
                out,
                "note: debug build; run with --release for the documented behavior and timings"
            );
        }
        Self {
            out,
            summary: String::new(),
            metrics: String::from("series,step,value\n"),
        }
    }

    pub fn line(&mut self, text: fmt::Arguments<'_>) -> Result<(), ExampleError> {
        let text = text.to_string();
        writeln!(self.out, "{text}")?;
        self.summary.push_str(&text);
        self.summary.push('\n');
        Ok(())
    }

    /// Appends one point to the machine-readable series; only finite values are accepted.
    pub fn metric(&mut self, series: &str, point: Point) -> Result<(), ExampleError> {
        let Point { step, value } = point;
        if !value.is_finite() {
            return Err(ExampleError::Check(format!(
                "metric {series} at step {step} is not finite"
            )));
        }

        self.metrics.push_str(&format!("{series},{step},{value}\n"));
        Ok(())
    }

    /// Writes `summary.txt`, and `metrics.csv` when at least one point was recorded.
    pub fn finish(self, directory: &Path) -> Result<(), ExampleError> {
        fs::create_dir_all(directory)?;
        fs::write(directory.join("summary.txt"), &self.summary)?;
        if self.metrics.lines().count() > 1 {
            fs::write(directory.join("metrics.csv"), &self.metrics)?;
        }
        Ok(())
    }
}

/// Fixed six-decimal text for a host value list, e.g. `[0.500000, -1.250000]`.
pub fn fixed(values: &[f32]) -> String {
    let parts: Vec<String> = values.iter().map(|value| format!("{value:.6}")).collect();
    format!("[{}]", parts.join(", "))
}
