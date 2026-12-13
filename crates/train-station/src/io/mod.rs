//! Saving and loading tensors as safetensors-compatible binary or JSON (`torch.save` /
//! `torch.load`, `safetensors`). Available with the `io` feature, on by default.
//!
//! One call saves or loads with the defaults, onto the calling thread's runtime:
//!
//! - [`Tensor::save`] / [`Tensor::load`]: one tensor as a safetensors-compatible binary file.
//! - [`Tensor::save_json`] / [`Tensor::load_json`]: one tensor as a JSON document.
//! - [`save_named`] / [`load_named`]: named tensors, such as a model's parameters, in one binary
//!   archive, loaded as a `BTreeMap<String, Tensor>`.
//!
//! ```
//! use train_station::Tensor;
//! use train_station::io::{load_named, save_named};
//!
//! let weight = Tensor::from_slice(&[1.0_f32, 2.0])?;
//! let directory = std::env::temp_dir();
//!
//! let path = directory.join("train_station_io_module_doc.safetensors");
//! weight.save(&path)?;
//! assert_eq!(Tensor::load(&path)?.to_vec::<f32>()?, [1.0, 2.0]);
//! std::fs::remove_file(&path)?;
//!
//! let path = directory.join("train_station_io_module_named_doc.safetensors");
//! save_named(&path, [("weight", &weight)])?;
//! assert_eq!(load_named(&path)?["weight"].to_vec::<f32>()?, [1.0, 2.0]);
//! std::fs::remove_file(&path)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The defaults are safe for files from anywhere: reading allocates in proportion to the
//! file's own length, and [`Limits::default`] bounds what a header can make the reader build
//! (rank, entry count, names, metadata, nesting). Writing checks the same header limits, so a
//! file written with the defaults reads back with them; data size is not limited either way.
//!
//! # Control
//!
//! - [`ArchiveOptions`] and [`JsonOptions`] configure writing: profile, digests, application
//!   fields, codecs, durability, write limits; pass them to [`Tensor::save_with`],
//!   [`Tensor::save_json_with`] or [`save_archive`].
//! - [`LoadContext`] is the one place to configure reading: the destination runtime, codec
//!   registry, read [`Limits`], required profile and digests, and `requires_grad` restoring;
//!   pass it to [`Tensor::load_with`], [`Tensor::load_json_with`], [`load_named_with`] or
//!   [`Archive::open_file_with`].
//! - [`Archive`] inspects an archive's header and loads any subset of its entries.
//! - The stream and in-memory forms ([`Tensor::write_binary`], [`Tensor::from_binary`],
//!   [`Tensor::write_json`], [`Tensor::from_json`], [`write_archive`], ...) read and write any
//!   reader, writer or buffer.
//! - [`Codec`] and [`CodecRegistry`] add custom dtypes. Files never load code.
//!
//! Files hold logical values, shapes and whether each tensor required gradients, never storage
//! layout, `.grad`, graph history or device placement. Loaded tensors are fresh CPU leaves; one
//! saved while it required gradients loads requiring them, as with `torch.save` / `torch.load`,
//! unless [`LoadContext::with_restore_requires_grad`] opts out. Both formats are specified in
//! docs/file-formats.md in the repository.
//!
//! [`Tensor::save`]: crate::Tensor::save
//! [`Tensor::load`]: crate::Tensor::load
//! [`Tensor::save_json`]: crate::Tensor::save_json
//! [`Tensor::load_json`]: crate::Tensor::load_json
//! [`Tensor::save_with`]: crate::Tensor::save_with
//! [`Tensor::save_json_with`]: crate::Tensor::save_json_with
//! [`Tensor::load_with`]: crate::Tensor::load_with
//! [`Tensor::load_json_with`]: crate::Tensor::load_json_with
//! [`Tensor::write_binary`]: crate::Tensor::write_binary
//! [`Tensor::from_binary`]: crate::Tensor::from_binary
//! [`Tensor::write_json`]: crate::Tensor::write_json
//! [`Tensor::from_json`]: crate::Tensor::from_json
mod atomic;
mod binary;
mod builtin;
mod codec;
mod context;
mod error;
mod json;
mod limits;
mod named;
mod sha256;
mod tensor_io;

pub use atomic::Durability;
pub use binary::{
    ApplicationFields, Archive, ArchiveMetadata, ArchiveOptions, ArchiveProfile, Encoding,
    EntryMetadata, ExtendedEncoding, ProfileRequirement, SINGLE_TENSOR_NAME, SafetensorsDtype,
    save_archive, write_archive,
};
pub use builtin::{
    Bf16Codec, BoolCodec, C64Codec, C128Codec, F16Codec, F32Codec, F64Codec, I8Codec, I16Codec,
    I32Codec, I64Codec, I128Codec, U8Codec, U16Codec, U32Codec, U64Codec, U128Codec,
};
pub use codec::{Codec, CodecIdentity, CodecRegistration, CodecRegistry, StreamStats};
pub use context::{LoadContext, LoadSession, WriteOptions};
pub use error::{IoError, IoErrorKind};
pub use json::{
    JsonFormat, JsonMetadata, JsonNumber, JsonObject, JsonOptions, JsonValue, MetadataFields,
};
pub use limits::{Limits, LimitsSpec, TensorExtent};
pub use named::{load_named, load_named_with, save_named};
pub use sha256::Sha256;
