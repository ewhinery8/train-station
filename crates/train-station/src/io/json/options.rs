//! Checked writer options.
use super::metadata::{JsonMetadata, MetadataFields};
use crate::io::{CodecRegistry, Durability, WriteOptions};

/// Output layout; both are valid JSON with identical content.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum JsonFormat {
    #[default]
    /// Compact JSON without indentation.
    Compact,
    /// Two-space indentation with one array element per line.
    Pretty,
}

/// Writer settings; defaults write the minimal document with built-in codecs.
/// Every setting is validated before the first byte is written.
#[derive(Clone, Debug)]
pub struct JsonOptions<'a> {
    format: JsonFormat,
    write: WriteOptions,
    registry: &'a CodecRegistry,
    durability: Durability,
    metadata: JsonMetadata,
    fields: MetadataFields,
}

impl Default for JsonOptions<'static> {
    fn default() -> Self {
        Self::new(CodecRegistry::builtins())
    }
}

impl<'a> JsonOptions<'a> {
    /// Options using `registry` to resolve the saved dtype's explicit codec.
    pub fn new(registry: &'a CodecRegistry) -> Self {
        Self {
            format: JsonFormat::Compact,
            write: WriteOptions::default(),
            registry,
            durability: Durability::Flush,
            metadata: JsonMetadata::new(),
            fields: MetadataFields::default(),
        }
    }

    #[inline]
    /// Selects compact or indented JSON with identical content.
    pub const fn with_format(mut self, format: JsonFormat) -> Self {
        self.format = format;
        self
    }

    /// Bounds rank, extents, conversion staging, metadata and nesting.
    #[inline]
    pub const fn with_write_options(mut self, write: WriteOptions) -> Self {
        self.write = write;
        self
    }

    #[inline]
    /// Selects the explicit registry used to encode the saved dtype.
    pub const fn with_registry(mut self, registry: &'a CodecRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Used by `save_json` only.
    #[inline]
    pub const fn with_durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// Supplies metadata and selects which supplied fields are serialized.
    #[inline]
    pub fn with_metadata(mut self, metadata: JsonMetadata, fields: MetadataFields) -> Self {
        self.metadata = metadata;
        self.fields = fields;
        self
    }

    #[inline]
    /// Selected JSON whitespace layout.
    pub const fn format(&self) -> JsonFormat {
        self.format
    }

    #[inline]
    /// Resource policy applied before and during writing.
    pub const fn write_options(&self) -> WriteOptions {
        self.write
    }

    #[inline]
    /// Registry used to resolve the saved dtype's codec.
    pub const fn registry(&self) -> &'a CodecRegistry {
        self.registry
    }

    #[inline]
    /// Durability requested for atomic file saves.
    pub const fn durability(&self) -> Durability {
        self.durability
    }

    #[inline]
    /// Supplied descriptive metadata, before writer field selection.
    pub const fn metadata(&self) -> &JsonMetadata {
        &self.metadata
    }

    #[inline]
    /// Allowlist of supplied metadata fields to serialize.
    pub const fn fields(&self) -> MetadataFields {
        self.fields
    }
}
