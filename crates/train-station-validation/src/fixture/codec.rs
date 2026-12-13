//! Bounded canonical fixture wire format.
use std::mem::size_of;

use super::{FORMAT_VERSION, Fixture, FixtureTensor, MAGIC, StorageBase, ViewRecipe};
use crate::{ValidationError, worker::ProtocolLimits};
pub(super) fn encode_fixture(
    fixture: &Fixture,
    limits: ProtocolLimits,
) -> Result<Vec<u8>, ValidationError> {
    fixture.validate_with(limits)?;

    let mut writer = Writer {
        bytes: Vec::new(),
        limit: limits.max_fixture_bytes(),
    };
    writer.extend_from_slice(MAGIC)?;
    writer.extend_from_slice(&FORMAT_VERSION.to_le_bytes())?;
    write_string(&mut writer, &fixture.version)?;
    write_u32(&mut writer, u32_len(fixture.bases.len())?)?;

    for base in &fixture.bases {
        write_string(&mut writer, &base.id)?;
        write_string(&mut writer, &base.dtype)?;
        write_string(&mut writer, &base.device)?;
        write_u32(&mut writer, u32_len(base.shape.len())?)?;
        for &dim in &base.shape {
            writer.extend_from_slice(&(dim as u64).to_le_bytes())?;
        }
        write_u32(&mut writer, u32_len(base.bytes.len())?)?;
        writer.extend_from_slice(&base.bytes)?;
    }

    write_u32(&mut writer, u32_len(fixture.tensors.len())?)?;
    for tensor in &fixture.tensors {
        encode_tensor(&mut writer, tensor, limits)?;
    }

    write_u32(&mut writer, u32_len(fixture.output_ordinals.len())?)?;
    for ordinal in &fixture.output_ordinals {
        writer.extend_from_slice(&ordinal.to_le_bytes())?;
    }

    match fixture.generation_seed {
        None => writer.push(0)?,
        Some(seed) => {
            writer.push(1)?;
            writer.extend_from_slice(&seed.to_le_bytes())?;
        }
    }

    Ok(writer.bytes)
}

fn encode_tensor(
    writer: &mut Writer,
    tensor: &FixtureTensor,
    limits: ProtocolLimits,
) -> Result<(), ValidationError> {
    if tensor.shape.len() > limits.max_rank() {
        return Err(ValidationError::setup(
            "fixture rank exceeds protocol limit",
        ));
    }

    write_string(writer, &tensor.name)?;
    write_u32(writer, u32_len(tensor.shape.len())?)?;
    for &dim in &tensor.shape {
        writer.extend_from_slice(&(dim as u64).to_le_bytes())?;
    }
    for &stride in &tensor.byte_strides {
        writer.extend_from_slice(&(stride as i64).to_le_bytes())?;
    }

    writer.extend_from_slice(&(tensor.byte_offset as u64).to_le_bytes())?;
    write_string(writer, &tensor.base_id)?;

    match &tensor.leaf_id {
        None => writer.push(0)?,
        Some(leaf_id) => {
            writer.push(1)?;
            write_string(writer, leaf_id)?;
        }
    }

    write_string(writer, &tensor.view_recipe.identifier()?)
}

pub(super) fn decode_fixture(
    bytes: &[u8],
    limits: ProtocolLimits,
) -> Result<Fixture, ValidationError> {
    if bytes.len() > limits.max_fixture_bytes() {
        return Err(ValidationError::parse("fixture exceeds protocol limit"));
    }

    let mut cursor = Cursor {
        bytes,
        offset: 0,
        budget: limits.max_decoded_alloc(),
    };

    let magic = cursor.read_exact(4)?;
    if magic != MAGIC {
        return Err(ValidationError::parse("invalid fixture magic"));
    }

    let version = u16::from_le_bytes(cursor.read_array()?);
    if version != FORMAT_VERSION {
        return Err(ValidationError::parse("unsupported fixture version"));
    }

    let fixture_version = cursor.read_string()?;
    if fixture_version != super::FIXTURE_FORMAT_VERSION {
        return Err(ValidationError::parse("unsupported fixture version"));
    }

    let base_count = cursor.read_u32()? as usize;
    if base_count > limits.max_tensor_count() {
        return Err(ValidationError::parse(
            "fixture base count exceeds protocol limit",
        ));
    }

    let mut bases = cursor.vector::<StorageBase>(base_count, 1)?;
    for _ in 0..base_count {
        let id = cursor.read_string()?;
        let dtype = cursor.read_string()?;
        let device = cursor.read_string()?;
        let rank = cursor.read_u32()? as usize;

        if rank > limits.max_rank() {
            return Err(ValidationError::parse(
                "fixture rank exceeds protocol limit",
            ));
        }

        let mut shape = cursor.vector::<usize>(rank, 8)?;
        for _ in 0..rank {
            shape.push(
                usize::try_from(cursor.read_u64()?)
                    .map_err(|_| ValidationError::parse("dimension exceeds platform range"))?,
            );
        }

        let nbytes = cursor.read_u32()? as usize;
        cursor.charge(nbytes)?;
        let data = cursor.read_exact(nbytes)?.to_vec();

        bases.push(StorageBase {
            id,
            dtype,
            device,
            shape,
            bytes: data,
        });
    }

    let tensor_count = cursor.read_u32()? as usize;
    if tensor_count > limits.max_tensor_count() {
        return Err(ValidationError::parse(
            "fixture tensor count exceeds protocol limit",
        ));
    }
    let mut tensors = cursor.vector::<FixtureTensor>(tensor_count, 1)?;
    for _ in 0..tensor_count {
        tensors.push(decode_tensor(&mut cursor, limits)?);
    }

    let ordinal_count = cursor.read_u32()? as usize;
    if ordinal_count > limits.max_tensor_count() {
        return Err(ValidationError::parse("output count exceeds limit"));
    }
    let mut output_ordinals = cursor.vector::<u32>(ordinal_count, 4)?;
    for _ in 0..ordinal_count {
        output_ordinals.push(u32::from_le_bytes(cursor.read_array()?));
    }

    let generation_seed = match cursor.read_u8()? {
        0 => None,
        1 => Some(u64::from_le_bytes(cursor.read_array()?)),
        _ => return Err(ValidationError::parse("invalid generation seed tag")),
    };

    if cursor.offset != cursor.bytes.len() {
        return Err(ValidationError::parse("trailing bytes after fixture"));
    }

    let fixture = Fixture {
        version: fixture_version,
        bases,
        tensors,
        output_ordinals,
        generation_seed,
    };

    fixture.validate_with(limits)?;
    Ok(fixture)
}

fn decode_tensor(
    cursor: &mut Cursor<'_>,
    limits: ProtocolLimits,
) -> Result<FixtureTensor, ValidationError> {
    let name = cursor.read_string()?;
    let rank = cursor.read_u32()? as usize;

    if rank > limits.max_rank() {
        return Err(ValidationError::parse(
            "fixture rank exceeds protocol limit",
        ));
    }

    let mut shape = cursor.vector::<usize>(rank, 8)?;
    for _ in 0..rank {
        shape.push(
            usize::try_from(cursor.read_u64()?)
                .map_err(|_| ValidationError::parse("dimension exceeds platform range"))?,
        );
    }

    let mut byte_strides = cursor.vector::<isize>(rank, 8)?;
    for _ in 0..rank {
        byte_strides.push(
            isize::try_from(cursor.read_i64()?)
                .map_err(|_| ValidationError::parse("stride exceeds platform range"))?,
        );
    }

    let byte_offset = usize::try_from(cursor.read_u64()?)
        .map_err(|_| ValidationError::parse("offset exceeds platform range"))?;
    let base_id = cursor.read_string()?;
    let leaf_id = match cursor.read_u8()? {
        0 => None,
        1 => Some(cursor.read_string()?),
        _ => return Err(ValidationError::parse("invalid leaf tag")),
    };
    let recipe = cursor.read_string()?;

    if recipe.starts_with("permute:")
        || recipe.starts_with("expand:")
        || recipe.starts_with("reshape:")
    {
        let body = recipe.split_once(':').expect("recipe prefix").1;
        let count = if body.is_empty() {
            0
        } else {
            body.bytes().filter(|&byte| byte == b',').count() + 1
        };

        if count > limits.max_rank() {
            return Err(ValidationError::parse("recipe rank exceeds limit"));
        }
        cursor.charge(count * size_of::<usize>())?;
    }
    let view_recipe = ViewRecipe::parse(&recipe)?;
    Ok(FixtureTensor {
        name,
        shape,
        byte_strides,
        byte_offset,
        base_id,
        leaf_id,
        view_recipe,
    })
}

struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
    budget: usize,
}

impl<'a> Cursor<'a> {
    fn charge(&mut self, bytes: usize) -> Result<(), ValidationError> {
        self.budget = self
            .budget
            .checked_sub(bytes)
            .ok_or_else(|| ValidationError::parse("decoded fixture allocation exceeds limit"))?;
        Ok(())
    }

    fn vector<T>(&mut self, count: usize, wire_width: usize) -> Result<Vec<T>, ValidationError> {
        if count > self.remaining() / wire_width {
            return Err(ValidationError::parse("truncated fixture vector"));
        }

        self.charge(
            count
                .checked_mul(size_of::<T>())
                .ok_or_else(|| ValidationError::parse("fixture allocation overflow"))?,
        )?;

        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| ValidationError::parse("fixture allocation failed"))?;

        Ok(values)
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.offset
    }

    fn read_exact(&mut self, count: usize) -> Result<&'a [u8], ValidationError> {
        if self.remaining() < count {
            return Err(ValidationError::parse("truncated fixture"));
        }

        let start = self.offset;
        self.offset += count;
        Ok(&self.bytes[start..self.offset])
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], ValidationError> {
        Ok(self.read_exact(N)?.try_into().expect("exact length"))
    }

    fn read_u8(&mut self) -> Result<u8, ValidationError> {
        Ok(self.read_exact(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, ValidationError> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    fn read_u64(&mut self) -> Result<u64, ValidationError> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    fn read_i64(&mut self) -> Result<i64, ValidationError> {
        Ok(i64::from_le_bytes(self.read_array()?))
    }

    fn read_string(&mut self) -> Result<String, ValidationError> {
        let count = self.read_u32()? as usize;

        if count > 256 {
            return Err(ValidationError::parse("string exceeds identifier bound"));
        }

        self.charge(count)?;
        let bytes = self.read_exact(count)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| ValidationError::parse("string is not utf-8"))
    }
}

fn write_u32(writer: &mut Writer, value: u32) -> Result<(), ValidationError> {
    writer.extend_from_slice(&value.to_le_bytes())?;
    Ok(())
}

fn write_string(writer: &mut Writer, text: &str) -> Result<(), ValidationError> {
    if text.len() > 256 {
        return Err(ValidationError::setup("string exceeds identifier bound"));
    }

    write_u32(writer, u32_len(text.len())?)?;
    writer.extend_from_slice(text.as_bytes())?;
    Ok(())
}

fn u32_len(value: usize) -> Result<u32, ValidationError> {
    u32::try_from(value).map_err(|_| ValidationError::setup("length exceeds u32"))
}

struct Writer {
    bytes: Vec<u8>,
    limit: usize,
}

impl Writer {
    fn extend_from_slice(&mut self, source: &[u8]) -> Result<(), ValidationError> {
        let end = self
            .bytes
            .len()
            .checked_add(source.len())
            .ok_or_else(|| ValidationError::setup("fixture size overflow"))?;

        if end > self.limit {
            return Err(ValidationError::setup("encoded fixture exceeds limit"));
        }

        if end > self.bytes.capacity() {
            let capacity = end
                .max(self.bytes.capacity().saturating_mul(2))
                .min(self.limit);
            self.bytes
                .try_reserve_exact(capacity - self.bytes.len())
                .map_err(|_| ValidationError::setup("fixture allocation failed"))?;
        }

        self.bytes.extend_from_slice(source);
        Ok(())
    }

    fn push(&mut self, byte: u8) -> Result<(), ValidationError> {
        self.extend_from_slice(&[byte])
    }
}
