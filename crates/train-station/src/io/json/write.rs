//! Streaming document writer: header, optional metadata, then bounded codec chunks as tokens.
use std::io::{self, Write};

use crate::Tensor;
use crate::io::json::emit::emit;
use crate::io::json::format::Formatter;
use crate::io::json::metadata::Selection;
use crate::io::json::options::JsonOptions;
use crate::io::json::schema::{
    CODEC_FIELD, CODEC_OBJECT_FIELDS, DATA_FIELD, DTYPE_FIELD, DTYPE_OBJECT_FIELDS, ENCODING_FIELD,
    ENCODING_HEX, ENCODING_VALUES, FORMAT, FORMAT_FIELD, Kind, METADATA_FIELD, REQUIRES_GRAD_FIELD,
    ROOT_FIELDS, SHAPE_FIELD, Token, VERSION, VERSION_FIELD,
};
use crate::io::{CodecRegistration, IoError, IoErrorKind, Limits};

struct Document<'a> {
    tensor: &'a Tensor,
    registration: &'a CodecRegistration,
    kind: Option<Kind>,
    token: Token,
    selection: Option<Selection<'a>>,
    limits: Limits,
}

/// Validates every setting against the tensor, then streams the document into `writer`.
/// A generic writer may hold a partial document if a later chunk fails.
pub(in crate::io) fn write<W: Write>(
    tensor: &Tensor,
    writer: W,
    options: &JsonOptions<'_>,
) -> Result<(), IoError> {
    let limits = options.write_options().limits();
    let dtype = tensor.dtype();
    let registration = options.registry().for_dtype(dtype.identity())?;
    let kind = Kind::from_dtype(dtype);

    let token = match kind {
        Some(kind) => {
            if registration.identity() != kind.codec_identity() {
                return Err(IoError::new(
                    IoErrorKind::UnsupportedCodec,
                    "options registry does not bind the built-in wire codec",
                ));
            }

            Token::Builtin(kind)
        }
        None => {
            let (codec, name) = (registration.identity(), dtype.name());
            if Kind::from_spelling(name).is_some() {
                return Err(IoError::new(
                    IoErrorKind::UnsupportedCodec,
                    "custom dtype name collides with a built-in spelling",
                ));
            }

            for text in [name, dtype.version(), codec.name, codec.version] {
                limits.check_name(text)?;
            }

            Token::Hex(codec.wire_width)
        }
    };

    limits.tensor_extent(tensor.shape(), (dtype, registration.identity().wire_width))?;
    limits.check_depth(token.depth())?;

    let selection = Selection::plan(options.metadata(), options.fields(), limits)?
        .map(|(selection, _)| selection);
    let document = Document {
        tensor,
        registration,
        kind,
        token,
        selection,
        limits,
    };
    document.write(&mut Formatter::new(writer, options.format()))
}

impl Document<'_> {
    fn write<W: Write>(&self, formatter: &mut Formatter<W>) -> Result<(), IoError> {
        formatter.begin_object()?;
        let mut populated = false;
        formatter.member(&mut populated, ROOT_FIELDS[FORMAT_FIELD])?;
        formatter.string(FORMAT)?;
        formatter.member(&mut populated, ROOT_FIELDS[VERSION_FIELD])?;
        formatter.display(VERSION)?;
        formatter.member(&mut populated, ROOT_FIELDS[DTYPE_FIELD])?;
        self.dtype(formatter)?;
        formatter.member(&mut populated, ROOT_FIELDS[SHAPE_FIELD])?;
        formatter.begin_array()?;
        let mut shape_populated = false;
        for dimension in self.tensor.shape() {
            formatter.element(&mut shape_populated)?;
            formatter.display(dimension)?;
        }
        formatter.end_array(shape_populated)?;

        formatter.member(&mut populated, ROOT_FIELDS[ENCODING_FIELD])?;
        formatter.string(if self.kind.is_some() {
            ENCODING_VALUES
        } else {
            ENCODING_HEX
        })?;

        if self.kind.is_none() {
            formatter.member(&mut populated, ROOT_FIELDS[CODEC_FIELD])?;
            self.codec(formatter)?;
        }

        // Only a tensor that requires gradients carries the member, so plain data keeps the
        // minimal document.
        if requires_grad(self.tensor) {
            formatter.member(&mut populated, ROOT_FIELDS[REQUIRES_GRAD_FIELD])?;
            formatter.raw(b"true")?;
        }

        if let Some(selection) = &self.selection {
            formatter.member(&mut populated, ROOT_FIELDS[METADATA_FIELD])?;
            selection.write(formatter)?;
        }

        formatter.member(&mut populated, ROOT_FIELDS[DATA_FIELD])?;
        self.data(formatter)?;
        formatter.end_object(populated)
    }

    fn dtype<W: Write>(&self, formatter: &mut Formatter<W>) -> Result<(), IoError> {
        if let Some(kind) = self.kind {
            return formatter.string(kind.spelling());
        }

        let dtype = self.tensor.dtype();
        formatter.begin_object()?;
        let mut populated = false;
        formatter.member(&mut populated, DTYPE_OBJECT_FIELDS[0])?;
        formatter.string(dtype.name())?;
        formatter.member(&mut populated, DTYPE_OBJECT_FIELDS[1])?;
        formatter.string(dtype.version())?;
        formatter.end_object(populated)
    }

    fn codec<W: Write>(&self, formatter: &mut Formatter<W>) -> Result<(), IoError> {
        let identity = self.registration.identity();
        formatter.begin_object()?;
        let mut populated = false;
        formatter.member(&mut populated, CODEC_OBJECT_FIELDS[0])?;
        formatter.string(identity.name)?;
        formatter.member(&mut populated, CODEC_OBJECT_FIELDS[1])?;
        formatter.string(identity.version)?;
        formatter.member(&mut populated, CODEC_OBJECT_FIELDS[2])?;
        formatter.display(identity.wire_width)?;
        formatter.end_object(populated)
    }

    fn data<W: Write>(&self, formatter: &mut Formatter<W>) -> Result<(), IoError> {
        formatter.begin_array()?;
        let mut sink = Sink {
            formatter,
            populated: false,
            token: self.token,
            width: self.registration.identity().wire_width,
            carry: Vec::new(),
            error: None,
        };

        let outcome = self
            .registration
            .encode(self.tensor, (&mut sink, self.limits));

        if let Some(error) = sink.error {
            return Err(error);
        }
        outcome?;

        sink.formatter.end_array(sink.populated)
    }
}

/// Whether the saved tensor records `requires_grad`: a requires-grad leaf or a recorded output
/// (saved as a leaf, as `torch.save` does) of a dtype that can require gradients.
pub(in crate::io) fn requires_grad(tensor: &Tensor) -> bool {
    tensor.tracks_grad() && tensor.dtype().caps().is_differentiable()
}

/// Codec chunk boundaries may split an element, so only that partial element is retained.
struct Sink<'a, W> {
    formatter: &'a mut Formatter<W>,
    populated: bool,
    token: Token,
    width: usize,
    carry: Vec<u8>,
    error: Option<IoError>,
}

impl<W: Write> Sink<'_, W> {
    fn tokens(&mut self, bytes: &[u8]) -> io::Result<()> {
        emit(self.token, bytes, (self.formatter, &mut self.populated)).map_err(|error| {
            self.error = Some(error);
            io::Error::other("JSON writer failed")
        })
    }
}

impl<W: Write> Write for Sink<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let mut rest = bytes;

        if !self.carry.is_empty() {
            let take = (self.width - self.carry.len()).min(rest.len());
            self.carry.extend_from_slice(&rest[..take]);
            rest = &rest[take..];

            if self.carry.len() == self.width {
                let element = std::mem::take(&mut self.carry);
                self.tokens(&element)?;
                self.carry = element;
                self.carry.clear();
            }
        }

        let whole = rest.len() / self.width * self.width;
        self.tokens(&rest[..whole])?;
        self.carry.extend_from_slice(&rest[whole..]);

        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
