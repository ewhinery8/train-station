//! Owned decoding of the native untimed observation packet. No native handles survive decoding.

use crate::fixture::FixtureDtype;
use crate::{ValidationError, ValidationErrorKind};

/// Exact published tensor snapshot, in logical row-major order.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(super) struct ObservedTensor {
    pub(super) dtype: u32,
    pub(super) shape: Vec<usize>,
    pub(super) bytes: Vec<u8>,
}

/// Storage liveness at each diagnostic disposal boundary; bits name output/left/right.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ObservedOwners {
    pub(super) leaf_before: u32,
    pub(super) live_before: u32,
    pub(super) after_result: u32,
    pub(super) after_alias: u32,
    pub(super) leaf_after: u32,
    /// v2 observes prepared leaf disposal separately; v1 has no such boundary.
    pub(super) after_leaf: Option<u32>,
}

impl ObservedOwners {
    /// Disposal of exported handles is insufficient while any observed backing remains live.
    #[inline]
    pub(super) const fn all_retired(self) -> bool {
        self.after_alias == 0
    }
}

/// The first tensor is the output; subsequent slots always follow original input order.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(super) struct TimedObservation {
    pub(super) retained_alias: bool,
    pub(super) owners: ObservedOwners,
    pub(super) tensors: Vec<Option<ObservedTensor>>,
}

impl TimedObservation {
    pub(super) fn decode(mut bytes: &[u8]) -> Result<Self, ValidationError> {
        let header = (0..8)
            .map(|_| integer(&mut bytes, 4).map(|value| value as u32))
            .collect::<Result<Vec<_>, _>>()?;

        if !matches!(header[0], 1 | 2) || header[1] > 1 || header[2] != 2 {
            return Err(malformed());
        }
        if header[3] > 3 || header[7] > 3 || header[4..7].iter().any(|mask| *mask > 7) {
            return Err(malformed());
        }
        let after_leaf = if header[0] == 2 {
            let mask = integer(&mut bytes, 4)? as u32;

            if mask > 7 {
                return Err(malformed());
            }
            Some(mask)
        } else {
            None
        };
        let owners = ObservedOwners {
            leaf_before: header[3],
            live_before: header[4],
            after_result: header[5],
            after_alias: header[6],
            leaf_after: header[7],
            after_leaf,
        };
        let tensors = (0..3)
            .map(|_| tensor(&mut bytes))
            .collect::<Result<Vec<_>, _>>()?;

        if !bytes.is_empty() {
            return Err(malformed());
        }
        Ok(Self {
            retained_alias: header[1] != 0,
            owners,
            tensors,
        })
    }
}

fn integer(bytes: &mut &[u8], width: usize) -> Result<u64, ValidationError> {
    let (value, rest) = bytes.split_at_checked(width).ok_or_else(malformed)?;
    *bytes = rest;

    Ok(value.iter().enumerate().fold(0, |result, (index, byte)| {
        result | (u64::from(*byte) << (index * 8))
    }))
}

fn tensor(bytes: &mut &[u8]) -> Result<Option<ObservedTensor>, ValidationError> {
    let dtype = integer(bytes, 4)? as u32;
    let rank = integer(bytes, 4)? as usize;

    // The remaining packet bounds rank before any rank-sized allocation.
    if rank > bytes.len() / 8 {
        return Err(malformed());
    }
    let shape = (0..rank)
        .map(|_| usize::try_from(integer(bytes, 8)?).map_err(|_| malformed()))
        .collect::<Result<Vec<_>, _>>()?;
    let count = usize::try_from(integer(bytes, 8)?).map_err(|_| malformed())?;
    let (values, rest) = bytes.split_at_checked(count).ok_or_else(malformed)?;
    *bytes = rest;

    if dtype == 0 {
        return if rank == 0 && count == 0 {
            Ok(None)
        } else {
            Err(malformed())
        };
    }
    let width = FixtureDtype::coded(dtype).ok_or_else(malformed)?.width;
    let expected = shape
        .iter()
        .try_fold(width, |size, dimension| size.checked_mul(*dimension));

    if expected != Some(count) {
        return Err(malformed());
    }
    Ok(Some(ObservedTensor {
        dtype,
        shape,
        bytes: values.to_vec(),
    }))
}

fn malformed() -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, "malformed timed observation")
}

#[cfg(test)]
mod tests;
