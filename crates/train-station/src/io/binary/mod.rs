//! Safetensors-framed binary Tensor archives with an optional Train Station profile. The
//! schema is documented in `docs/binary-v1.md`.
mod digest;
mod header;
mod profile;
mod read;
mod write;

pub use header::SafetensorsDtype;
pub use profile::{ApplicationFields, ArchiveMetadata, ArchiveProfile, ProfileRequirement};
pub use read::{Archive, ArchiveReadOptions, Encoding, EntryMetadata, ExtendedEncoding};
pub use write::{ArchiveOptions, save_archive, write_archive};

pub(in crate::io) use digest::hex_digit;
pub(in crate::io) use read::read_single;
pub(in crate::io) use write::to_vec;

/// Entry name used by the single-Tensor `TensorIo` methods.
pub const SINGLE_TENSOR_NAME: &str = "tensor";
