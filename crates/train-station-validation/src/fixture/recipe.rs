//! Canonical view recipe identifiers.
use crate::ValidationError;
/// How a fixture tensor is reconstructed from its base storage.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum ViewRecipe {
    Identity,
    DetachAlias,
    Transpose {
        dim0: isize,
        dim1: isize,
    },
    Permute {
        dims: Vec<isize>,
    },
    Slice {
        dim: isize,
        start: usize,
        end: usize,
    },
    Unsqueeze {
        dim: isize,
    },
    Squeeze {
        dim: Option<isize>,
    },
    Expand {
        shape: Vec<usize>,
    },
    Reshape {
        shape: Vec<usize>,
    },
    /// Reverse axis `dim` with `Tensor::index` (a negative-stride view).
    Reverse {
        dim: usize,
    },
}

impl ViewRecipe {
    pub fn parse(identifier: &str) -> Result<Self, ValidationError> {
        if identifier.len() > 256 {
            return Err(ValidationError::setup(
                "view recipe exceeds identifier limit",
            ));
        }
        if identifier == "identity" {
            return Ok(Self::Identity);
        }
        if identifier == "detach_alias" {
            return Ok(Self::DetachAlias);
        }
        if let Some(rest) = identifier.strip_prefix("transpose:") {
            let (dim0, dim1) = split_two_isize(rest)?;
            return Ok(Self::Transpose { dim0, dim1 });
        }
        if let Some(rest) = identifier.strip_prefix("permute:") {
            return Ok(Self::Permute {
                dims: parse_isize_list(rest)?,
            });
        }
        if let Some(rest) = identifier.strip_prefix("slice:") {
            return parse_slice(rest);
        }
        if let Some(rest) = identifier.strip_prefix("unsqueeze:") {
            return Ok(Self::Unsqueeze {
                dim: parse_isize(rest)?,
            });
        }
        if identifier == "squeeze" {
            return Ok(Self::Squeeze { dim: None });
        }
        if let Some(rest) = identifier.strip_prefix("squeeze:") {
            return Ok(Self::Squeeze {
                dim: Some(parse_isize(rest)?),
            });
        }
        if let Some(rest) = identifier.strip_prefix("expand:") {
            return Ok(Self::Expand {
                shape: parse_usize_list(rest)?,
            });
        }
        if let Some(rest) = identifier.strip_prefix("reshape:") {
            return Ok(Self::Reshape {
                shape: parse_usize_list(rest)?,
            });
        }
        if let Some(rest) = identifier.strip_prefix("reverse:") {
            return Ok(Self::Reverse {
                dim: parse_usize(rest)?,
            });
        }
        Err(ValidationError::setup("unknown view recipe"))
    }

    pub fn identifier(&self) -> Result<String, ValidationError> {
        let text = match self {
            Self::Identity => "identity".to_string(),
            Self::DetachAlias => "detach_alias".to_string(),
            Self::Transpose { dim0, dim1 } => format!("transpose:{dim0}:{dim1}"),
            Self::Permute { dims } => format!("permute:{}", join_isize(dims)),
            Self::Slice { dim, start, end } => format!("slice:{dim}:{start}:{end}"),
            Self::Unsqueeze { dim } => format!("unsqueeze:{dim}"),
            Self::Squeeze { dim: None } => "squeeze".to_string(),
            Self::Squeeze { dim: Some(dim) } => format!("squeeze:{dim}"),
            Self::Expand { shape } => format!("expand:{}", join_usize(shape)),
            Self::Reshape { shape } => format!("reshape:{}", join_usize(shape)),
            Self::Reverse { dim } => format!("reverse:{dim}"),
        };

        if text.len() > 256 {
            return Err(ValidationError::setup(
                "view recipe identifier exceeds 256 bytes",
            ));
        }
        Ok(text)
    }
}

fn split_two_isize(text: &str) -> Result<(isize, isize), ValidationError> {
    let mut parts = text.split(':');
    let dim0 = parse_isize(
        parts
            .next()
            .ok_or_else(|| ValidationError::setup("transpose recipe"))?,
    )?;
    let dim1 = parse_isize(
        parts
            .next()
            .ok_or_else(|| ValidationError::setup("transpose recipe"))?,
    )?;

    if parts.next().is_some() {
        return Err(ValidationError::setup("transpose recipe"));
    }
    Ok((dim0, dim1))
}

fn parse_slice(text: &str) -> Result<ViewRecipe, ValidationError> {
    let mut parts = text.split(':');
    let dim = parse_isize(
        parts
            .next()
            .ok_or_else(|| ValidationError::setup("slice recipe"))?,
    )?;
    let start = parse_usize(
        parts
            .next()
            .ok_or_else(|| ValidationError::setup("slice recipe"))?,
    )?;
    let end = parse_usize(
        parts
            .next()
            .ok_or_else(|| ValidationError::setup("slice recipe"))?,
    )?;

    if parts.next().is_some() {
        return Err(ValidationError::setup("slice recipe"));
    }
    Ok(ViewRecipe::Slice { dim, start, end })
}

fn parse_isize_list(text: &str) -> Result<Vec<isize>, ValidationError> {
    if text.is_empty() {
        return Ok(Vec::new());
    }

    let mut values = Vec::with_capacity(text.split(',').count());
    for item in text.split(',') {
        values.push(parse_isize(item)?);
    }

    Ok(values)
}

fn parse_usize_list(text: &str) -> Result<Vec<usize>, ValidationError> {
    if text.is_empty() {
        return Ok(Vec::new());
    }

    let mut values = Vec::with_capacity(text.split(',').count());
    for item in text.split(',') {
        values.push(parse_usize(item)?);
    }

    Ok(values)
}

fn parse_isize(text: &str) -> Result<isize, ValidationError> {
    text.parse()
        .map_err(|_| ValidationError::setup("invalid signed integer"))
}

fn parse_usize(text: &str) -> Result<usize, ValidationError> {
    text.parse()
        .map_err(|_| ValidationError::setup("invalid unsigned integer"))
}

fn join_isize(values: &[isize]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn join_usize(values: &[usize]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",")
}
