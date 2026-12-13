//! Safetensors-framed binary tensor archives with an optional Train Station profile. The format
//! is specified in docs/file-formats.md in the repository.
mod digest;
mod header;
mod profile;
mod read;
mod requires_grad;
mod write;

pub use header::SafetensorsDtype;
pub use profile::{ApplicationFields, ArchiveMetadata, ArchiveProfile, ProfileRequirement};
pub use read::{Archive, Encoding, EntryMetadata, ExtendedEncoding};
pub use write::{ArchiveOptions, save_archive, write_archive};

pub(in crate::io) use digest::hex_digit;
pub(in crate::io) use read::read_single;
pub(in crate::io) use write::to_vec;

/// Entry name of the single tensor in archives written by [`Tensor::save`](crate::Tensor::save)
/// and the other single-tensor binary methods, which read only archives with exactly that entry.
pub const SINGLE_TENSOR_NAME: &str = "tensor";
