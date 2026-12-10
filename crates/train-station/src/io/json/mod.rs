//! Version-1 JSON Tensor persistence. The schema is documented in `docs/json-v1.md`.
mod emit;
pub(in crate::io) mod format;
mod header;
pub(in crate::io) mod lexer;
mod metadata;
mod options;
mod parse;
pub(in crate::io) mod read;
mod schema;
#[cfg(test)]
mod tests;
mod token;
mod value;
pub(in crate::io) mod write;

pub use metadata::{JsonMetadata, MetadataFields};
pub use options::{JsonFormat, JsonOptions};
pub(in crate::io) use schema::Kind;
pub use value::{JsonNumber, JsonObject, JsonValue};
