//! Typed, ordered lifecycle observations; absent input gradients keep their ordinal.

use train_station::Tensor;

use super::EncodedTensor;
use crate::ValidationError;
use crate::fixture::FixtureDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum PublicationRole {
    Output,
    InputGradient,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct PublicationSlot {
    stage: u32,
    role: PublicationRole,
    ordinal: u32,
    dtype: u32,
    shape: Vec<u64>,
    device: String,
    payload: Option<u32>,
}

impl PublicationSlot {
    pub fn new(
        identity: (u32, PublicationRole, u32),
        metadata: (u32, Vec<u64>, String),
        payload: Option<u32>,
    ) -> Self {
        let (stage, role, ordinal) = identity;
        let (dtype, shape, device) = metadata;
        Self {
            stage,
            role,
            ordinal,
            dtype,
            shape,
            device,
            payload,
        }
    }

    pub(crate) fn tensor(
        identity: (u32, PublicationRole, u32),
        tensor: &Tensor,
        payload: Option<u32>,
    ) -> Result<Self, ValidationError> {
        let dtype = FixtureDtype::named(tensor.dtype().name())
            .ok_or_else(|| ValidationError::setup("proof publication dtype is unknown"))?;
        Ok(Self::new(
            identity,
            (
                dtype.code,
                tensor.shape().iter().map(|&extent| extent as u64).collect(),
                tensor.device().name().to_string(),
            ),
            payload,
        ))
    }

    #[inline]
    pub const fn stage(&self) -> u32 {
        self.stage
    }
    #[inline]
    pub const fn role(&self) -> PublicationRole {
        self.role
    }
    #[inline]
    pub const fn ordinal(&self) -> u32 {
        self.ordinal
    }
    #[inline]
    pub const fn dtype(&self) -> u32 {
        self.dtype
    }
    #[inline]
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }
    #[inline]
    pub fn device(&self) -> &str {
        &self.device
    }
    #[inline]
    pub const fn payload(&self) -> Option<u32> {
        self.payload
    }
}

pub(super) fn validate(
    slots: &[PublicationSlot],
    values: &[EncodedTensor],
) -> Result<(), ValidationError> {
    let mut next_payload = 0;
    let mut previous = None;

    for slot in slots {
        let role = match slot.role {
            PublicationRole::Output => 0,
            PublicationRole::InputGradient => 1,
        };
        let identity = (slot.stage, role, slot.ordinal);

        if previous.is_some_and(|previous| previous >= identity) || slot.device.is_empty() {
            return Err(ValidationError::setup(
                "proof publication slots are unordered or duplicated",
            ));
        }

        previous = Some(identity);
        let dtype = FixtureDtype::coded(slot.dtype)
            .ok_or_else(|| ValidationError::setup("proof publication dtype is unknown"))?;

        if let Some(index) = slot.payload {
            if index as usize != next_payload {
                return Err(ValidationError::setup(
                    "proof publication payload order differs",
                ));
            }

            let value = values
                .get(next_payload)
                .ok_or_else(|| ValidationError::setup("proof publication payload is missing"))?;
            let bytes = slot
                .shape
                .iter()
                .try_fold(dtype.width as u64, |bytes, &extent| {
                    bytes.checked_mul(extent)
                });

            if value.shape() != slot.shape || bytes != Some(value.bytes().len() as u64) {
                return Err(ValidationError::setup(
                    "proof publication metadata differs from payload",
                ));
            }

            next_payload += 1;
        } else if slot.role != PublicationRole::InputGradient {
            return Err(ValidationError::setup("proof output cannot be absent"));
        }
    }

    if next_payload != values.len() {
        return Err(ValidationError::setup(
            "proof publication payload has no slot",
        ));
    }

    Ok(())
}

#[cfg(test)]
mod tests;
