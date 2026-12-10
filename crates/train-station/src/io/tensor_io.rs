//! Single-tensor persistence in JSON and binary form through the [`TensorIo`] trait.
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Seek, Write};
use std::path::Path;

use crate::Tensor;
use crate::io::{
    ArchiveOptions, IoError, JsonMetadata, JsonOptions, LoadContext, atomic, binary, json,
};

/// JSON persistence for [`Tensor`]. Saving observes completed host values; loading creates a
/// fresh untracked CPU tensor in the context's runtime.
///
/// Loaders read the document starting at the reader's current position through its end; that
/// extent is bounded by `Limits::encoded_bytes`, preflighted in full, then decoded in a second
/// pass. Trailing content after the root object is an error. The reader's position afterwards
/// is unspecified. Neither a path nor a seekable reader implies an immutable input: the second
/// pass revalidates against the preflight and reports `Integrity` on change.
pub trait TensorIo: Sized {
    /// Minimal compact document with default limits.
    fn to_json(&self) -> Result<String, IoError>;
    /// The returned `String` owns the whole document; use `write_json` to stream.
    fn to_json_with(&self, options: &JsonOptions<'_>) -> Result<String, IoError>;
    /// Streams bounded chunks. A failed generic writer may hold a partial document.
    fn write_json(&self, writer: impl Write, options: &JsonOptions<'_>) -> Result<(), IoError>;
    /// Atomically replaces `path`: a failure before the replacement keeps the old file and
    /// removes the temporary; `IoErrorKind::Durability` means committed but unconfirmed.
    fn save_json(&self, path: impl AsRef<Path>, options: &JsonOptions<'_>) -> Result<(), IoError>;
    /// Loads a tensor from JSON text.
    fn from_json(text: &str, context: &LoadContext<'_>) -> Result<Self, IoError>;
    /// Loads a tensor from UTF-8 JSON bytes.
    fn from_json_bytes(bytes: &[u8], context: &LoadContext<'_>) -> Result<Self, IoError>;
    /// Loads a tensor from a seekable reader positioned at the start of the document.
    fn read_json(reader: impl Read + Seek, context: &LoadContext<'_>) -> Result<Self, IoError>;
    /// Loads a tensor from the JSON file at `path`.
    fn load_json(path: impl AsRef<Path>, context: &LoadContext<'_>) -> Result<Self, IoError>;
    /// As `read_json`, also returning the document's metadata (empty when absent).
    fn read_json_with_metadata(
        reader: impl Read + Seek,
        context: &LoadContext<'_>,
    ) -> Result<(Self, JsonMetadata), IoError>;
    /// As `load_json`, also returning the document's metadata (empty when absent).
    fn load_json_with_metadata(
        path: impl AsRef<Path>,
        context: &LoadContext<'_>,
    ) -> Result<(Self, JsonMetadata), IoError>;
    /// The tensor as a safetensors-framed archive with the single entry `tensor`, in one
    /// exactly sized `Vec`. See `docs/binary-v1.md`.
    fn to_binary(&self, options: &ArchiveOptions<'_>) -> Result<Vec<u8>, IoError>;
    /// Streams the single-entry archive. A failed generic writer may hold a partial archive;
    /// with digests the payload is traversed twice.
    fn write_binary(&self, writer: impl Write, options: &ArchiveOptions<'_>)
    -> Result<(), IoError>;
    /// Atomically replaces `path` (see [`TensorIo::save_json`] for the failure contract).
    fn save_binary(
        &self,
        path: impl AsRef<Path>,
        options: &ArchiveOptions<'_>,
    ) -> Result<(), IoError>;
    /// Accepts exactly one entry named `tensor`; other names and multi-entry archives fail.
    fn from_binary(bytes: &[u8], context: &LoadContext<'_>) -> Result<Self, IoError>;
    /// As `from_binary`, reading the archive from a seekable reader.
    fn read_binary(reader: impl Read + Seek, context: &LoadContext<'_>) -> Result<Self, IoError>;
    /// As `from_binary`, reading the archive file at `path`.
    fn load_binary(path: impl AsRef<Path>, context: &LoadContext<'_>) -> Result<Self, IoError>;
}

impl TensorIo for Tensor {
    fn to_json(&self) -> Result<String, IoError> {
        self.to_json_with(&JsonOptions::default())
    }

    fn to_json_with(&self, options: &JsonOptions<'_>) -> Result<String, IoError> {
        let mut document = Vec::new();
        json::write::write(self, &mut document, options)?;
        Ok(String::from_utf8(document).expect("the JSON writer emits UTF-8"))
    }

    fn write_json(&self, writer: impl Write, options: &JsonOptions<'_>) -> Result<(), IoError> {
        let capacity = options.write_options().limits().buffer_capacity();
        let mut buffered = BufWriter::with_capacity(capacity, writer);
        json::write::write(self, &mut buffered, options)?;
        buffered.flush()?;
        Ok(())
    }

    fn save_json(&self, path: impl AsRef<Path>, options: &JsonOptions<'_>) -> Result<(), IoError> {
        atomic::write_atomic(path.as_ref(), options.durability(), |file| {
            self.write_json(file, options)
        })
    }

    fn from_json(text: &str, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::from_json_bytes(text.as_bytes(), context)
    }

    fn from_json_bytes(bytes: &[u8], context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_json(Cursor::new(bytes), context)
    }

    fn read_json(reader: impl Read + Seek, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_json_with_metadata(reader, context).map(|(tensor, _)| tensor)
    }

    fn load_json(path: impl AsRef<Path>, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_json(File::open(path)?, context)
    }

    fn read_json_with_metadata(
        reader: impl Read + Seek,
        context: &LoadContext<'_>,
    ) -> Result<(Self, JsonMetadata), IoError> {
        json::read::read(reader, context)
    }

    fn load_json_with_metadata(
        path: impl AsRef<Path>,
        context: &LoadContext<'_>,
    ) -> Result<(Self, JsonMetadata), IoError> {
        Self::read_json_with_metadata(File::open(path)?, context)
    }

    fn to_binary(&self, options: &ArchiveOptions<'_>) -> Result<Vec<u8>, IoError> {
        binary::to_vec(&[(binary::SINGLE_TENSOR_NAME, self)], options)
    }

    fn write_binary(
        &self,
        writer: impl Write,
        options: &ArchiveOptions<'_>,
    ) -> Result<(), IoError> {
        binary::write_archive(writer, &[(binary::SINGLE_TENSOR_NAME, self)], options)
    }

    fn save_binary(
        &self,
        path: impl AsRef<Path>,
        options: &ArchiveOptions<'_>,
    ) -> Result<(), IoError> {
        binary::save_archive(path, &[(binary::SINGLE_TENSOR_NAME, self)], options)
    }

    fn from_binary(bytes: &[u8], context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_binary(Cursor::new(bytes), context)
    }

    fn read_binary(reader: impl Read + Seek, context: &LoadContext<'_>) -> Result<Self, IoError> {
        binary::read_single(reader, context)
    }

    fn load_binary(path: impl AsRef<Path>, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_binary(File::open(path)?, context)
    }
}
