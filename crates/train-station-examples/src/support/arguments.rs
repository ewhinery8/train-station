//! The command-line option the tutorials share.
use std::path::PathBuf;

use crate::ExampleError;

/// Parsed command line: `[--output DIRECTORY]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Arguments {
    /// Directory receiving the summary, metrics and artifacts.
    pub output: PathBuf,
}

impl Arguments {
    /// Parses the process arguments for `program`.
    pub fn from_environment(program: &str) -> Result<Self, ExampleError> {
        Self::parse(program, std::env::args().skip(1))
    }

    /// Parses `arguments`. The default output is `<temp>/train-station-examples/<program>`.
    pub fn parse(
        program: &str,
        arguments: impl IntoIterator<Item = String>,
    ) -> Result<Self, ExampleError> {
        let mut parsed = Self {
            output: std::env::temp_dir()
                .join("train-station-examples")
                .join(program),
        };

        let mut arguments = arguments.into_iter();
        while let Some(argument) = arguments.next() {
            match argument.as_str() {
                "--output" => {
                    parsed.output = arguments
                        .next()
                        .ok_or_else(|| ExampleError::Argument("--output needs a directory".into()))?
                        .into();
                }
                _ => {
                    return Err(ExampleError::Argument(format!(
                        "`{argument}` is not an option of {program}"
                    )));
                }
            }
        }

        Ok(parsed)
    }
}
