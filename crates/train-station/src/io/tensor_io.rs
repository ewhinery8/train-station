//! Single-tensor persistence in JSON and binary form, as inherent methods of [`Tensor`].
use std::fs::File;
use std::io::{BufWriter, Cursor, Read, Seek, Write};
use std::path::Path;

use crate::io::{
    ArchiveOptions, IoError, JsonMetadata, JsonOptions, LoadContext, atomic, binary, json,
};
use crate::{Tensor, default_runtime};

/// Single-tensor persistence (`torch.save` / `torch.load`, `safetensors`), with the `io`
/// feature.
///
/// [`Tensor::save`] and [`Tensor::load`] are the one-call forms: a safetensors-compatible
/// binary file in the Train Station v1 profile, written with the default [`ArchiveOptions`] and
/// loaded onto the calling thread's runtime ([`default_runtime`]) with the default read limits.
/// [`Tensor::save_json`] and [`Tensor::load_json`] do the same with JSON. For control, the
/// `_with` forms take [`ArchiveOptions`], [`JsonOptions`] or a [`LoadContext`], and the stream
/// and in-memory forms read and write any reader, writer or buffer.
///
/// Saving writes logical values, shape and whether the tensor requires gradients (a recorded
/// output saves as a leaf that requires them), never storage layout, `.grad`, graph history or
/// device identity; save [`Tensor::detach`] to write plain data. Loading creates a fresh leaf on
/// the CPU device of the runtime, with no gradient. It requires gradients when the file says
/// so, unless the context opts out with [`LoadContext::with_restore_requires_grad`]. The formats
/// are specified in docs/file-formats.md in the repository.
///
/// Loaders read from the reader's current position through its end. The JSON loader
/// preflights the whole document, then decodes it in a second pass that revalidates against the
/// first. Neither a path nor a seekable reader implies an immutable input: a source that changes
/// during a load fails with [`IoErrorKind::Integrity`](crate::io::IoErrorKind::Integrity).
/// The reader's position after a load is unspecified.
///
/// Device tensors are not saved implicitly: copy them to the host first.
///
/// # Examples
///
/// ```
/// use train_station::Tensor;
///
/// let tensor = Tensor::from_slice(&[1.0_f32, 2.0, 3.0])?;
/// let directory = std::env::temp_dir();
///
/// let binary = directory.join("train_station_tensor_io_doc.safetensors");
/// tensor.save(&binary)?;
/// assert_eq!(Tensor::load(&binary)?.to_vec::<f32>()?, [1.0, 2.0, 3.0]);
/// std::fs::remove_file(&binary)?;
///
/// let json = directory.join("train_station_tensor_io_doc.json");
/// tensor.save_json(&json)?;
/// assert_eq!(Tensor::load_json(&json)?.to_vec::<f32>()?, [1.0, 2.0, 3.0]);
/// std::fs::remove_file(&json)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// With explicit options and a destination runtime:
///
/// ```
/// use train_station::io::{ArchiveOptions, LoadContext};
/// use train_station::{BuiltinCpuProvider, Runtime, Tensor};
///
/// let runtime = Runtime::builder().install(BuiltinCpuProvider)?.build()?;
/// let tensor = runtime.enter(|| Tensor::from_slice(&[1.0_f32, 2.0, 3.0]))?;
/// let path = std::env::temp_dir().join("train_station_tensor_io_with_doc.safetensors");
///
/// tensor.save_with(&path, &ArchiveOptions::default().with_digests(true))?;
/// let loaded = Tensor::load_with(&path, &LoadContext::new(&runtime).with_required_digests(true))?;
/// assert_eq!(loaded.to_vec::<f32>()?, [1.0, 2.0, 3.0]);
/// std::fs::remove_file(&path)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl Tensor {
    /// Atomically replaces the file at `path` with a safetensors-compatible archive holding
    /// this tensor as its single entry `tensor`, with the default [`ArchiveOptions`]
    /// (`torch.save`, `safetensors.torch.save_file`).
    ///
    /// # Errors
    /// The errors of [`Tensor::save_with`].
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), IoError> {
        self.save_with(path, &ArchiveOptions::default())
    }

    /// Atomically replaces the file at `path` with a single-entry archive written with
    /// `options`.
    ///
    /// A failure before the replacement keeps the old file and removes the temporary file.
    ///
    /// # Errors
    /// The errors of [`Tensor::write_binary`], and
    /// [`IoErrorKind::FileCommit`](crate::io::IoErrorKind::FileCommit) or
    /// [`IoErrorKind::Durability`](crate::io::IoErrorKind::Durability) as for
    /// [`Tensor::save_json_with`].
    pub fn save_with(
        &self,
        path: impl AsRef<Path>,
        options: &ArchiveOptions<'_>,
    ) -> Result<(), IoError> {
        binary::save_archive(path, &[(binary::SINGLE_TENSOR_NAME, self)], options)
    }

    /// Loads the tensor from the archive file at `path` onto the calling thread's runtime with
    /// the default read limits (`torch.load`, `safetensors.torch.load_file`). The archive must
    /// hold exactly one entry named `tensor`.
    ///
    /// # Errors
    /// The errors of [`Tensor::load_with`], and
    /// [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor) if the calling thread has no runtime
    /// and cannot create one.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let runtime = default_runtime()?;
        Self::load_with(path, &LoadContext::new(&runtime))
    }

    /// Loads the tensor from the archive file at `path`, as [`Tensor::from_binary`].
    ///
    /// # Errors
    /// The errors of [`Tensor::read_binary`]; a file that cannot be opened is
    /// [`IoErrorKind::Io`](crate::io::IoErrorKind::Io).
    pub fn load_with(path: impl AsRef<Path>, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_binary(File::open(path)?, context)
    }

    /// Serializes to a safetensors-framed archive with the single entry `tensor`, in one
    /// exactly sized `Vec` (`safetensors.torch.save`).
    ///
    /// # Errors
    /// - [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor) if the tensor is not on a host
    ///   device or its values cannot be realized.
    /// - [`IoErrorKind::UnsupportedCodec`](crate::io::IoErrorKind::UnsupportedCodec) if the
    ///   options' registry has no codec for the dtype or does not bind the built-in codec, the
    ///   profile is [`ArchiveProfile::Portable`](crate::io::ArchiveProfile::Portable) and the
    ///   dtype has no safetensors code, or a custom dtype name collides with a built-in
    ///   spelling.
    /// - [`IoErrorKind::Limit`](crate::io::IoErrorKind::Limit) if rank, extent, names, header
    ///   or archive size exceed the write limits.
    pub fn to_binary(&self, options: &ArchiveOptions<'_>) -> Result<Vec<u8>, IoError> {
        binary::to_vec(&[(binary::SINGLE_TENSOR_NAME, self)], options)
    }

    /// Streams the single-entry archive to `writer`. A failed writer may hold a partial
    /// archive; use [`Tensor::save_with`] for all-or-nothing file replacement. With digests the
    /// payload is traversed twice.
    ///
    /// # Errors
    /// The errors of [`Tensor::to_binary`], and
    /// [`IoErrorKind::Io`](crate::io::IoErrorKind::Io) if `writer` fails.
    pub fn write_binary(
        &self,
        writer: impl Write,
        options: &ArchiveOptions<'_>,
    ) -> Result<(), IoError> {
        binary::write_archive(writer, &[(binary::SINGLE_TENSOR_NAME, self)], options)
    }

    /// Loads a tensor from archive bytes (`safetensors.torch.load`). The archive must hold
    /// exactly one entry named `tensor`.
    ///
    /// # Errors
    /// - [`IoErrorKind::MalformedData`](crate::io::IoErrorKind::MalformedData) if the archive is
    ///   malformed, does not hold exactly one entry named `tensor`, does not satisfy the
    ///   context's profile requirement, or marks a dtype that cannot require gradients as
    ///   requiring them.
    /// - [`IoErrorKind::UnsupportedVersion`](crate::io::IoErrorKind::UnsupportedVersion) for a
    ///   profile or codec version this crate does not read.
    /// - [`IoErrorKind::UnsupportedCodec`](crate::io::IoErrorKind::UnsupportedCodec) if the
    ///   entry's dtype or codec is unknown or not registered in the context.
    /// - [`IoErrorKind::Limit`](crate::io::IoErrorKind::Limit) if the archive exceeds the
    ///   context's limits.
    /// - [`IoErrorKind::Integrity`](crate::io::IoErrorKind::Integrity) if the archive is
    ///   truncated, changed during the load, fails a declared digest or lacks one the context
    ///   requires.
    /// - [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor) if the tensor cannot be built,
    ///   or its saved `requires_grad` cannot be restored because the runtime's catalog has no
    ///   gradient support.
    pub fn from_binary(bytes: &[u8], context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_binary(Cursor::new(bytes), context)
    }

    /// Loads a tensor from a seekable reader, as [`Tensor::from_binary`].
    ///
    /// # Errors
    /// The errors of [`Tensor::from_binary`], and
    /// [`IoErrorKind::Io`](crate::io::IoErrorKind::Io) if reading or seeking fails.
    pub fn read_binary(
        reader: impl Read + Seek,
        context: &LoadContext<'_>,
    ) -> Result<Self, IoError> {
        binary::read_single(reader, context)
    }

    /// Atomically replaces the file at `path` with a compact JSON document written with the
    /// default [`JsonOptions`].
    ///
    /// # Errors
    /// The errors of [`Tensor::save_json_with`].
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), IoError> {
        self.save_json_with(path, &JsonOptions::default())
    }

    /// Atomically replaces the file at `path` with a JSON document written with `options`.
    ///
    /// A failure before the replacement keeps the old file and removes the temporary file.
    ///
    /// # Errors
    /// The errors of [`Tensor::write_json`], and:
    /// - [`IoErrorKind::FileCommit`](crate::io::IoErrorKind::FileCommit) if replacing the
    ///   destination failed; the old file is kept.
    /// - [`IoErrorKind::Durability`](crate::io::IoErrorKind::Durability) if the file was
    ///   replaced but the sync requested by [`Durability::Sync`](crate::io::Durability::Sync)
    ///   could not be confirmed.
    pub fn save_json_with(
        &self,
        path: impl AsRef<Path>,
        options: &JsonOptions<'_>,
    ) -> Result<(), IoError> {
        atomic::write_atomic(path.as_ref(), options.durability(), |file| {
            self.write_json(file, options)
        })
    }

    /// Loads a tensor from the JSON file at `path` onto the calling thread's runtime with the
    /// default read limits.
    ///
    /// # Errors
    /// The errors of [`Tensor::load_json_with`], and
    /// [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor) if the calling thread has no
    /// runtime and cannot create one.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self, IoError> {
        let runtime = default_runtime()?;
        Self::load_json_with(path, &LoadContext::new(&runtime))
    }

    /// Loads a tensor from the JSON file at `path`.
    ///
    /// # Errors
    /// The errors of [`Tensor::read_json`]; a file that cannot be opened is
    /// [`IoErrorKind::Io`](crate::io::IoErrorKind::Io).
    pub fn load_json_with(
        path: impl AsRef<Path>,
        context: &LoadContext<'_>,
    ) -> Result<Self, IoError> {
        Self::read_json(File::open(path)?, context)
    }

    /// Serializes to a compact JSON document with the default options.
    ///
    /// # Errors
    /// See [`Tensor::to_json_with`].
    pub fn to_json(&self) -> Result<String, IoError> {
        self.to_json_with(&JsonOptions::default())
    }

    /// Serializes to a JSON document held in one `String`; use [`Tensor::write_json`] to
    /// stream instead.
    ///
    /// # Errors
    /// - [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor) if the tensor is not on a host
    ///   device or its values cannot be realized.
    /// - [`IoErrorKind::UnsupportedCodec`](crate::io::IoErrorKind::UnsupportedCodec) if the
    ///   options' registry has no codec for the dtype or does not bind the built-in codec, or a
    ///   custom dtype name collides with a built-in spelling.
    /// - [`IoErrorKind::Limit`](crate::io::IoErrorKind::Limit) if rank, extent, names, selected
    ///   metadata or nesting exceed the write limits.
    pub fn to_json_with(&self, options: &JsonOptions<'_>) -> Result<String, IoError> {
        let mut document = Vec::new();
        json::write::write(self, &mut document, options)?;
        Ok(String::from_utf8(document).expect("the JSON writer emits UTF-8"))
    }

    /// Streams a JSON document to `writer` in bounded chunks. A failed writer may hold a
    /// partial document; use [`Tensor::save_json_with`] for all-or-nothing file replacement.
    ///
    /// # Errors
    /// The errors of [`Tensor::to_json_with`], and
    /// [`IoErrorKind::Io`](crate::io::IoErrorKind::Io) if `writer` fails.
    pub fn write_json(&self, writer: impl Write, options: &JsonOptions<'_>) -> Result<(), IoError> {
        let capacity = options.write_options().limits().buffer_capacity();
        let mut buffered = BufWriter::with_capacity(capacity, writer);
        json::write::write(self, &mut buffered, options)?;
        buffered.flush()?;
        Ok(())
    }

    /// Loads a tensor from JSON text.
    ///
    /// # Errors
    /// - [`IoErrorKind::MalformedData`](crate::io::IoErrorKind::MalformedData) if the text is
    ///   not a tensor document, has trailing content, its data does not match its shape, or it
    ///   marks a dtype that cannot require gradients (not real floating or complex) as
    ///   requiring them.
    /// - [`IoErrorKind::UnsupportedVersion`](crate::io::IoErrorKind::UnsupportedVersion) for a
    ///   document or codec version this crate does not read.
    /// - [`IoErrorKind::UnsupportedCodec`](crate::io::IoErrorKind::UnsupportedCodec) if the
    ///   dtype or codec is not registered in the context.
    /// - [`IoErrorKind::Limit`](crate::io::IoErrorKind::Limit) if the document exceeds the
    ///   context's limits.
    /// - [`IoErrorKind::Integrity`](crate::io::IoErrorKind::Integrity) if the source changed
    ///   between the two passes.
    /// - [`IoErrorKind::Tensor`](crate::io::IoErrorKind::Tensor) if the tensor cannot be built,
    ///   or its saved `requires_grad` cannot be restored because the runtime's catalog has no
    ///   gradient support.
    pub fn from_json(text: &str, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::from_json_bytes(text.as_bytes(), context)
    }

    /// Loads a tensor from UTF-8 JSON bytes.
    ///
    /// # Errors
    /// The errors of [`Tensor::from_json`]; bytes that are not valid UTF-8 are
    /// [`IoErrorKind::MalformedData`](crate::io::IoErrorKind::MalformedData).
    pub fn from_json_bytes(bytes: &[u8], context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_json(Cursor::new(bytes), context)
    }

    /// Loads a tensor from a seekable reader positioned at the start of the document.
    ///
    /// # Errors
    /// The errors of [`Tensor::from_json`], and
    /// [`IoErrorKind::Io`](crate::io::IoErrorKind::Io) if reading or seeking fails.
    pub fn read_json(reader: impl Read + Seek, context: &LoadContext<'_>) -> Result<Self, IoError> {
        Self::read_json_with_metadata(reader, context).map(|(tensor, _)| tensor)
    }

    /// As [`Tensor::read_json`], also returning the document's metadata (empty when absent).
    ///
    /// # Errors
    /// The errors of [`Tensor::read_json`].
    pub fn read_json_with_metadata(
        reader: impl Read + Seek,
        context: &LoadContext<'_>,
    ) -> Result<(Self, JsonMetadata), IoError> {
        json::read::read(reader, context)
    }

    /// As [`Tensor::load_json_with`], also returning the document's metadata (empty when
    /// absent).
    ///
    /// # Errors
    /// The errors of [`Tensor::load_json_with`].
    pub fn load_json_with_metadata(
        path: impl AsRef<Path>,
        context: &LoadContext<'_>,
    ) -> Result<(Self, JsonMetadata), IoError> {
        Self::read_json_with_metadata(File::open(path)?, context)
    }
}
