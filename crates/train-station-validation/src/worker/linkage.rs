//! ELF needed-entries and loader-map torch contamination checks.

use std::path::Path;

use crate::{ValidationError, ValidationErrorKind};

const TORCH_MARKERS: &[&str] = &["libtorch", "libc10", "libcaffe2"];

/// Linked shared-object names from a 64-bit little-endian ELF `DT_NEEDED` list.
pub fn needed_libraries(path: &Path) -> Result<Vec<String>, ValidationError> {
    let bytes = std::fs::read(path)
        .map_err(|error| ValidationError::new(ValidationErrorKind::Process, error.to_string()))?;
    parse_needed(&bytes)
}

/// True when a needed-name or loader map line names a Torch library.
#[inline]
pub fn names_torch(name: &str) -> bool {
    TORCH_MARKERS
        .iter()
        .any(|marker| name.to_ascii_lowercase().contains(marker))
}

pub fn parse_needed(bytes: &[u8]) -> Result<Vec<String>, ValidationError> {
    if bytes.len() < 64 || bytes[..4] != *b"\x7fELF" {
        return Err(ValidationError::process("not an ELF file"));
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err(ValidationError::process("ELF must be 64-bit little-endian"));
    }

    let phoff = read_u64(bytes, 32)?;
    let phentsize = read_u16(bytes, 54)? as usize;
    let phnum = read_u16(bytes, 56)? as usize;

    if phentsize < 56 {
        return Err(ValidationError::process("program header too small"));
    }

    let mut loads = Vec::new();
    let mut dynamic = None;
    for index in 0..phnum {
        let start = usize::try_from(phoff)
            .ok()
            .and_then(|off| off.checked_add(index.checked_mul(phentsize)?))
            .ok_or_else(|| ValidationError::process("program header overflow"))?;

        let header = slice(bytes, start, phentsize)?;
        let p_type = read_u32(header, 0)?;
        let p_offset = read_u64(header, 8)?;
        let p_vaddr = read_u64(header, 16)?;
        let p_filesz = read_u64(header, 32)?;

        if p_type == 1 {
            loads.push((p_vaddr, p_offset, p_filesz));
        } else if p_type == 2 {
            dynamic = Some((p_offset, p_filesz));
        }
    }

    let (dyn_off, dyn_size) =
        dynamic.ok_or_else(|| ValidationError::process("missing PT_DYNAMIC"))?;
    parse_dynamic(bytes, (dyn_off, dyn_size), &loads)
}

fn parse_dynamic(
    bytes: &[u8],
    table_span: (u64, u64),
    loads: &[(u64, u64, u64)],
) -> Result<Vec<String>, ValidationError> {
    let offset =
        usize::try_from(table_span.0).map_err(|_| ValidationError::process("dynamic offset"))?;
    let size =
        usize::try_from(table_span.1).map_err(|_| ValidationError::process("dynamic size"))?;
    let table = slice(bytes, offset, size)?;

    let mut needed = Vec::new();
    let mut strtab = None;
    for chunk in table.as_chunks::<16>().0 {
        let tag = i64::from_le_bytes(chunk[..8].try_into().expect("tag"));
        let value = u64::from_le_bytes(chunk[8..].try_into().expect("value"));

        match tag {
            1 => needed.push(value),
            5 => strtab = Some(value),
            0 => break,
            _ => {}
        }
    }

    let strtab = strtab.ok_or_else(|| ValidationError::process("missing DT_STRTAB"))?;
    let file_strtab = vaddr_to_offset(strtab, loads)?;

    let mut names = Vec::with_capacity(needed.len());
    for relative in needed {
        let start = file_strtab
            .checked_add(relative)
            .ok_or_else(|| ValidationError::process("strtab overflow"))?;

        names.push(read_cstr(bytes, start)?);
    }

    Ok(names)
}

fn vaddr_to_offset(vaddr: u64, loads: &[(u64, u64, u64)]) -> Result<u64, ValidationError> {
    for (p_vaddr, p_offset, p_filesz) in loads {
        if vaddr >= *p_vaddr && vaddr.saturating_sub(*p_vaddr) < *p_filesz {
            return Ok(p_offset + (vaddr - p_vaddr));
        }
    }
    Err(ValidationError::process("DT_STRTAB not in PT_LOAD"))
}

fn read_cstr(bytes: &[u8], start: u64) -> Result<String, ValidationError> {
    let start = usize::try_from(start).map_err(|_| ValidationError::process("strtab index"))?;
    let rest = bytes
        .get(start..)
        .ok_or_else(|| ValidationError::process("strtab truncated"))?;
    let end = rest
        .iter()
        .position(|byte| *byte == 0)
        .ok_or_else(|| ValidationError::process("unterminated soname"))?;
    String::from_utf8(rest[..end].to_vec()).map_err(|_| ValidationError::process("soname utf-8"))
}

fn slice(bytes: &[u8], start: usize, len: usize) -> Result<&[u8], ValidationError> {
    let end = start
        .checked_add(len)
        .ok_or_else(|| ValidationError::process("slice overflow"))?;
    bytes
        .get(start..end)
        .ok_or_else(|| ValidationError::process("truncated ELF"))
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16, ValidationError> {
    Ok(u16::from_le_bytes(
        slice(bytes, offset, 2)?.try_into().expect("u16"),
    ))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32, ValidationError> {
    Ok(u32::from_le_bytes(
        slice(bytes, offset, 4)?.try_into().expect("u32"),
    ))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64, ValidationError> {
    Ok(u64::from_le_bytes(
        slice(bytes, offset, 8)?.try_into().expect("u64"),
    ))
}

#[cfg(test)]
mod tests;
