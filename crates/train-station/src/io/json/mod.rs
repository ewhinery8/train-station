//! Version-1 JSON tensor persistence. The format is specified in docs/file-formats.md in the
//! repository.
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

pub(in crate::io) use lexer::retag;
pub use metadata::{JsonMetadata, MetadataFields};
pub use options::{JsonFormat, JsonOptions};
pub(in crate::io) use schema::Kind;
pub use value::{JsonNumber, JsonObject, JsonValue};
