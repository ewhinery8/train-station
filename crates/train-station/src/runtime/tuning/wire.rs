//! Bounded little-endian reading and writing for exported tuning records.
//!
//! The reader never trusts a length it reads: every take checks the bytes remaining
//! first and returns `None` instead of panicking or allocating, so arbitrary input
//! can at worst be rejected.

use crate::runtime::tuning::digest::Fnv1a;

/// Appends fixed-width fields to a buffer.
pub(super) struct Writer(Vec<u8>);

impl Writer {
    pub(super) const fn new() -> Self {
        Self(Vec::new())
    }

    pub(super) fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub(super) fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub(super) fn raw(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    /// A `u16` length, then the bytes. Callers keep every field far below 64 KiB.
    pub(super) fn field(&mut self, bytes: &[u8]) {
        self.u16(bytes.len().min(usize::from(u16::MAX)) as u16);
        self.raw(&bytes[..bytes.len().min(usize::from(u16::MAX))]);
    }

    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

/// Reads fixed-width fields from a byte slice, never past its end.
pub(super) struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    pub(super) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    pub(super) fn take(&mut self, count: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(count)?;
        let taken = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(taken)
    }

    pub(super) fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|bytes| bytes[0])
    }

    pub(super) fn u16(&mut self) -> Option<u16> {
        self.take(2)
            .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub(super) fn u32(&mut self) -> Option<u32> {
        let bytes = self.take(4)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    }

    pub(super) fn u64(&mut self) -> Option<u64> {
        let bytes = self.take(8)?;
        Some(u64::from_le_bytes(bytes.try_into().ok()?))
    }

    /// A `u16` length, then that many bytes.
    pub(super) fn field(&mut self) -> Option<&'a [u8]> {
        let count = usize::from(self.u16()?);
        self.take(count)
    }

    pub(super) const fn is_empty(&self) -> bool {
        self.at == self.bytes.len()
    }
}

/// FNV-1a 64 over `bytes`: the export's trailing checksum.
pub(super) fn checksum(bytes: &[u8]) -> u64 {
    Fnv1a::new().bytes(bytes).finish()
}
