//! Options for writing a tensor as JSON.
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

/// Settings for writing a tensor as JSON: layout, limits, codec registry, durability and
/// metadata.
///
/// The defaults write a compact document with the built-in codecs, the default limits,
/// [`Durability::Flush`] and no metadata. Every setting is checked before the first byte is
/// written.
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
    /// The default options with `registry` in place of the built-in codec registry.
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
    /// Selects compact or indented output; the content is identical.
    pub const fn with_format(mut self, format: JsonFormat) -> Self {
        self.format = format;
        self
    }

    /// Sets the limits applied while writing: rank, extent, conversion staging, metadata and
    /// nesting.
    #[inline]
    pub const fn with_write_options(mut self, write: WriteOptions) -> Self {
        self.write = write;
        self
    }

    #[inline]
    /// Selects the codec registry used to encode the tensor's dtype.
    pub const fn with_registry(mut self, registry: &'a CodecRegistry) -> Self {
        self.registry = registry;
        self
    }

    /// Sets the durability of [`Tensor::save_json`](crate::Tensor::save_json) and
    /// [`Tensor::save_json_with`](crate::Tensor::save_json_with); other writers ignore it.
    #[inline]
    pub const fn with_durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }

    /// Supplies metadata and selects which of its fields are written. Fields not selected in
    /// `fields` are left out.
    #[inline]
    pub fn with_metadata(mut self, metadata: JsonMetadata, fields: MetadataFields) -> Self {
        self.metadata = metadata;
        self.fields = fields;
        self
    }

    #[inline]
    /// The output layout.
    pub const fn format(&self) -> JsonFormat {
        self.format
    }

    #[inline]
    /// The write limits.
    pub const fn write_options(&self) -> WriteOptions {
        self.write
    }

    #[inline]
    /// The codec registry.
    pub const fn registry(&self) -> &'a CodecRegistry {
        self.registry
    }

    #[inline]
    /// The durability used by file saves.
    pub const fn durability(&self) -> Durability {
        self.durability
    }

    #[inline]
    /// The supplied metadata, before field selection.
    pub const fn metadata(&self) -> &JsonMetadata {
        &self.metadata
    }

    #[inline]
    /// The metadata fields selected for writing.
    pub const fn fields(&self) -> MetadataFields {
        self.fields
    }
}
