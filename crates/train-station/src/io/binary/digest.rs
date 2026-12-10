//! SHA-256 declarations: lowercase hexadecimal text and the streaming adapters that feed it.
use std::io::{self, Read, Take, Write};

use crate::io::Sha256;

/// Bytes in a SHA-256 digest.
pub(in crate::io) const DIGEST_BYTES: usize = 32;
/// Characters in the lowercase hexadecimal form of one digest.
pub(in crate::io) const DIGEST_HEX: usize = 2 * DIGEST_BYTES;

const HEX: &[u8; 16] = b"0123456789abcdef";

pub(in crate::io) fn encode_hex(digest: &[u8; DIGEST_BYTES]) -> [u8; DIGEST_HEX] {
    let mut text = [0u8; DIGEST_HEX];

    for (pair, byte) in text.as_chunks_mut::<2>().0.iter_mut().zip(digest) {
        pair[0] = HEX[usize::from(byte >> 4)];
        pair[1] = HEX[usize::from(byte & 15)];
    }

    text
}

/// One lowercase hexadecimal digit; uppercase and other bytes fail.
#[inline]
pub(in crate::io) fn hex_digit(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        _ => None,
    }
}

/// Exactly 64 lowercase hexadecimal digits; uppercase, other lengths and other bytes fail.
pub(in crate::io) fn decode_hex(text: &str) -> Option<[u8; DIGEST_BYTES]> {
    if text.len() != DIGEST_HEX {
        return None;
    }

    let mut digest = [0u8; DIGEST_BYTES];
    for (byte, pair) in digest.iter_mut().zip(text.as_bytes().as_chunks::<2>().0) {
        *byte = hex_digit(pair[0])? << 4 | hex_digit(pair[1])?;
    }

    Some(digest)
}

pub(in crate::io) fn finish(hasher: Sha256) -> [u8; DIGEST_BYTES] {
    hasher.finalize()
}

/// Optionally hashes the bytes an encoder produced, forwarding to `inner`.
/// A `None` sink only hashes (the digest pass of a generic writer).
pub(in crate::io) struct Tee<'a> {
    inner: Option<&'a mut dyn Write>,
    hasher: Option<Sha256>,
}

impl<'a> Tee<'a> {
    pub(in crate::io) fn new(inner: Option<&'a mut dyn Write>, hashed: bool) -> Self {
        Self {
            inner,
            hasher: hashed.then(Sha256::new),
        }
    }

    pub(in crate::io) fn digest(self) -> Option<[u8; DIGEST_BYTES]> {
        self.hasher.map(finish)
    }
}

impl Write for Tee<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let taken = match &mut self.inner {
            Some(inner) => inner.write(bytes)?,
            None => bytes.len(),
        };

        if let Some(hasher) = &mut self.hasher {
            hasher.update(&bytes[..taken]);
        }

        Ok(taken)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.as_mut().map_or(Ok(()), |inner| inner.flush())
    }
}

/// Reads exactly one declared payload range, optionally hashing every byte the
/// decoder consumes, so the declared digest covers the canonical wire bytes actually used.
pub(in crate::io) struct Meter<'a, R: Read> {
    inner: Take<&'a mut R>,
    hasher: Option<Sha256>,
}

impl<'a, R: Read> Meter<'a, R> {
    pub(in crate::io) fn new(reader: &'a mut R, (length, hashed): (usize, bool)) -> Self {
        Self {
            inner: reader.take(length as u64),
            hasher: hashed.then(Sha256::new),
        }
    }

    pub(in crate::io) fn digest(self) -> Option<[u8; DIGEST_BYTES]> {
        self.hasher.map(finish)
    }
}

impl<R: Read> Read for Meter<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let taken = self.inner.read(buffer)?;

        if let Some(hasher) = &mut self.hasher {
            hasher.update(&buffer[..taken]);
        }

        Ok(taken)
    }
}
