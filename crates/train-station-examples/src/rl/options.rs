//! The `--preset` and `--actions` options, on top of the shared `--output`.
use crate::rl::config::{ActionMode, Preset};
use crate::{Arguments, ExampleError};

/// Which optional flags a program accepts; the default accepts none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Accepted {
    /// `--actions discrete|continuous`.
    pub actions: bool,
}

/// The reinforcement-learning options of one run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Options {
    pub preset: Preset,
    /// Present only when `--actions` was given.
    pub actions: Option<ActionMode>,
}

/// Parses the process arguments of `program`; `defaults` is the preset used without `--preset`.
pub fn parse_options(
    program: &str,
    defaults: Preset,
    accepted: Accepted,
) -> Result<(Arguments, Options), ExampleError> {
    parse_arguments(program, (defaults, accepted), std::env::args().skip(1))
}

/// [`parse_options`] over explicit `arguments`, with the default preset and accepted flags as
/// one `setup`.
pub fn parse_arguments(
    program: &str,
    (defaults, accepted): (Preset, Accepted),
    arguments: impl IntoIterator<Item = String>,
) -> Result<(Arguments, Options), ExampleError> {
    let mut options = Options {
        preset: defaults,
        actions: None,
    };
    let mut rest = Vec::new();
    let mut arguments = arguments.into_iter();

    while let Some(argument) = arguments.next() {
        let is_actions = argument == "--actions" && accepted.actions;
        if argument != "--preset" && !is_actions {
            rest.push(argument);
            continue;
        }

        let value = arguments
            .next()
            .ok_or_else(|| ExampleError::Argument(format!("{argument} needs a value")))?;
        if is_actions {
            options.actions = Some(parse_actions(&value)?);
        } else {
            options.preset = Preset::parse(&value)?;
        }
    }

    Ok((Arguments::parse(program, rest)?, options))
}

fn parse_actions(name: &str) -> Result<ActionMode, ExampleError> {
    match name {
        "discrete" => Ok(ActionMode::Discrete),
        "continuous" => Ok(ActionMode::Continuous),
        _ => Err(ExampleError::Argument(format!(
            "`{name}` is not an action mode (discrete, continuous)"
        ))),
    }
}
