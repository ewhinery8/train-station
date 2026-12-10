//! Compact metadata transport. Tensor payloads remain identified by length and SHA-256.

use super::{
    Admission, FixtureMetadata, MAGIC, SeedMetadata, StageMetadata, TensorMetadata, invalid,
};
use crate::ValidationError;
use crate::worker::{CaseRequest, MessageKind, decode_frame_with, encode_frame_with};

pub(super) fn blob(output: &mut Vec<u8>, bytes: &[u8]) {
    output.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    output.extend_from_slice(bytes);
}

fn shape(output: &mut Vec<u8>, values: &[usize]) {
    output.extend_from_slice(&(values.len() as u32).to_le_bytes());
    for value in values {
        output.extend_from_slice(&(*value as u64).to_le_bytes());
    }
}

fn fixture(output: &mut Vec<u8>, fixture: &FixtureMetadata) {
    output.extend_from_slice(&(fixture.tensors.len() as u32).to_le_bytes());

    for tensor in &fixture.tensors {
        for text in [&tensor.dtype, &tensor.device, &tensor.base_id] {
            blob(output, text.as_bytes());
        }
        shape(output, &tensor.base_shape);
        output.extend_from_slice(&(tensor.byte_count as u64).to_le_bytes());
        output.extend_from_slice(&tensor.content_sha256);
        shape(output, &tensor.shape);

        for stride in &tensor.strides {
            output.extend_from_slice(&(*stride as i64).to_le_bytes());
        }
        output.extend_from_slice(&(tensor.offset as u64).to_le_bytes());
        blob(output, tensor.leaf_id.as_deref().unwrap_or("").as_bytes());
        blob(output, tensor.recipe.as_bytes());
    }

    output.extend_from_slice(&(fixture.ordinals.len() as u32).to_le_bytes());
    for ordinal in &fixture.ordinals {
        output.extend_from_slice(&ordinal.to_le_bytes());
    }
}

pub(super) fn encode(admission: &Admission) -> Result<Vec<u8>, ValidationError> {
    let mut output = MAGIC.to_vec();
    output.extend_from_slice(&admission.request_sha256);
    output.extend_from_slice(&admission.fixture_sha256);
    blob(&mut output, &admission.request.encode(super::LIMITS)?);

    output.push(u8::from(admission.outer_seed.is_some()));
    if let Some(seed) = &admission.outer_seed {
        shape(&mut output, &seed.shape);
        output.extend_from_slice(&(seed.byte_count as u64).to_le_bytes());
        output.extend_from_slice(&seed.content_sha256);
    }

    output.extend_from_slice(&admission.permission.to_le_bytes());
    output.extend_from_slice(&(admission.stages.len() as u32).to_le_bytes());
    for stage in &admission.stages {
        blob(&mut output, &stage.attributes);
        fixture(&mut output, &stage.inputs);
        output.push(u8::from(stage.seed.is_some()));
        if let Some(seed) = &stage.seed {
            fixture(&mut output, seed);
        }
    }

    encode_frame_with(MessageKind::Admission, &output, super::LIMITS)
}

pub(super) fn decode(payload: &[u8]) -> Result<Admission, ValidationError> {
    let mut input = Input {
        bytes: payload,
        offset: 0,
    };

    if input.take(8)? != MAGIC {
        return Err(invalid("admission version"));
    }

    let request_sha256 = input.take(32)?.try_into().expect("digest width");
    let fixture_sha256 = input.take(32)?.try_into().expect("digest width");
    let (kind, request) = decode_frame_with(input.blob()?, super::LIMITS)?;

    if kind != MessageKind::Request {
        return Err(invalid("admission request frame kind"));
    }

    let request = CaseRequest::decode(request, super::LIMITS)?;
    if !request.fixture().is_empty() || request.seed().is_some() {
        return Err(invalid(
            "admission metadata cannot carry numerical input bytes",
        ));
    }

    let outer_seed = match input.take(1)?[0] {
        0 => None,
        1 => Some(SeedMetadata {
            shape: input.shape()?,
            byte_count: input.extent()?,
            content_sha256: input.take(32)?.try_into().expect("digest width"),
        }),
        _ => return Err(invalid("admission outer seed tag")),
    };

    let permission = input.word()?;
    let count = input.word()?;

    if !(1..=2).contains(&permission) || count > 4 {
        return Err(invalid("admission permission or stage count"));
    }

    let mut stages = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let attributes = input.blob()?.to_vec();
        let inputs = input.fixture()?;
        let seed = match input.take(1)?[0] {
            0 => None,
            1 => Some(input.fixture()?),
            _ => return Err(invalid("admission seed tag")),
        };
        stages.push(StageMetadata {
            attributes,
            inputs,
            seed,
        });
    }

    if input.offset != payload.len() {
        return Err(invalid("trailing admission metadata"));
    }

    Ok(Admission {
        request,
        request_sha256,
        fixture_sha256,
        outer_seed,
        permission,
        stages,
    })
}

struct Input<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Input<'a> {
    fn take(&mut self, length: usize) -> Result<&'a [u8], ValidationError> {
        let end = self
            .offset
            .checked_add(length)
            .ok_or_else(|| invalid("admission size overflow"))?;
        let result = self
            .bytes
            .get(self.offset..end)
            .ok_or_else(|| invalid("truncated admission metadata"))?;
        self.offset = end;
        Ok(result)
    }

    fn word(&mut self) -> Result<u32, ValidationError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("word width"),
        ))
    }

    fn extent(&mut self) -> Result<usize, ValidationError> {
        usize::try_from(u64::from_le_bytes(
            self.take(8)?.try_into().expect("extent width"),
        ))
        .map_err(|_| invalid("admission extent exceeds platform"))
    }

    fn blob(&mut self) -> Result<&'a [u8], ValidationError> {
        let count = self.word()? as usize;
        self.take(count)
    }

    fn text(&mut self) -> Result<String, ValidationError> {
        let bytes = self.blob()?;

        if bytes.len() > 4096 {
            return Err(invalid("admission identifier limit"));
        }

        String::from_utf8(bytes.to_vec()).map_err(|_| invalid("admission identifier UTF-8"))
    }

    fn shape(&mut self) -> Result<Vec<usize>, ValidationError> {
        let count = self.word()?;

        if count > 17 {
            return Err(invalid("admission rank limit"));
        }

        (0..count).map(|_| self.extent()).collect()
    }

    fn fixture(&mut self) -> Result<FixtureMetadata, ValidationError> {
        let count = self.word()?;

        if count > 4096 {
            return Err(invalid("admission tensor count limit"));
        }

        let mut tensors = Vec::with_capacity(count as usize);

        for _ in 0..count {
            let dtype = self.text()?;
            let device = self.text()?;
            let base_id = self.text()?;
            let base_shape = self.shape()?;
            let byte_count = self.extent()?;
            let content_sha256 = self.take(32)?.try_into().expect("digest width");
            let shape = self.shape()?;
            let strides = (0..shape.len())
                .map(|_| {
                    Ok(
                        i64::from_le_bytes(self.take(8)?.try_into().expect("stride width"))
                            as isize,
                    )
                })
                .collect::<Result<Vec<_>, ValidationError>>()?;
            let offset = self.extent()?;
            let leaf_id = self.text()?;
            let recipe = self.text()?;

            tensors.push(TensorMetadata {
                dtype,
                device,
                base_id,
                base_shape,
                byte_count,
                content_sha256,
                shape,
                strides,
                offset,
                leaf_id: (!leaf_id.is_empty()).then_some(leaf_id),
                recipe,
            });
        }

        let count = self.word()?;
        if count == 0 || count > 4096 {
            return Err(invalid("admission output count limit"));
        }

        let ordinals = (0..count)
            .map(|_| self.word())
            .collect::<Result<Vec<_>, _>>()?;

        if ordinals
            .iter()
            .enumerate()
            .any(|(index, ordinal)| ordinals[..index].contains(ordinal))
        {
            return Err(invalid("admission duplicate output ordinal"));
        }

        Ok(FixtureMetadata { tensors, ordinals })
    }
}
