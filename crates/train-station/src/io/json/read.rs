//! Two-pass seekable reader: complete preflight, then bounded decoding into a builder.
use std::io::{self, Read, Seek, SeekFrom};

use crate::Tensor;
use crate::io::limits::exceeded;
use crate::io::{
    CodecRegistration, CodecRegistry, IoError, IoErrorKind, Limits, LimitsSpec, LoadContext,
    LoadSession,
};

use super::header::{CodecField, DtypeField, Encoding};
use super::lexer::Lexer;
use super::metadata::JsonMetadata;
use super::parse::{State, first};
use super::schema::{
    CODEC_FIELD, DATA_FIELD, DTYPE_FIELD, ENCODING_FIELD, ENCODING_HEX, ENCODING_VALUES, FORMAT,
    FORMAT_FIELD, METADATA_FIELD, REQUIRED_ROOT, REQUIRES_GRAD_FIELD, ROOT_FIELDS, SHAPE_FIELD,
    Token, VERSION, VERSION_FIELD,
};

#[derive(Clone, Debug, PartialEq)]
struct Header {
    dtype: DtypeField,
    shape: Vec<usize>,
    encoding: Encoding,
    codec: Option<CodecField>,
    requires_grad: bool,
    metadata: JsonMetadata,
}
struct Parsed {
    header: Header,
    count: usize,
    tensor: Option<Tensor>,
}
struct Resolved<'c> {
    header: Header,
    registration: &'c CodecRegistration,
    token: Token,
    elements: usize,
    wire_bytes: usize,
}
struct Decode<'a, 'c> {
    session: &'a mut LoadSession<'c>,
    resolved: &'a Resolved<'c>,
}

fn root<R: Read>(
    lexer: &mut Lexer<R>,
    state: &mut State,
    mut decode: Option<Decode<'_, '_>>,
) -> Result<Parsed, IoError> {
    lexer.begin(b'{')?;
    let (mut started, mut seen, mut unknown) = (true, 0, false);
    let (mut dtype, mut shape, mut encoding, mut codec) = (None, None, None, None);
    let (mut metadata, mut data, mut requires_grad) = (JsonMetadata::new(), (0, None), false);
    let mut unknown_names = std::collections::BTreeSet::new();

    while lexer.next(&mut started, b'}')? {
        let name = lexer.string(state.limits.spec().encoded_bytes)?;
        let Some(index) = ROOT_FIELDS.iter().position(|known| *known == name) else {
            if !unknown_names.insert(name) {
                return Err(lexer.error("duplicate member name"));
            }
            unknown = true;
            lexer.colon()?;
            lexer.skip()?;
            continue;
        };

        first(lexer, &mut seen, index)?;
        lexer.colon()?;

        match index {
            FORMAT_FIELD => {
                if state.text(lexer, false)? != FORMAT {
                    return Err(lexer.number_error("not a train-station.tensor document"));
                }
            }
            VERSION_FIELD => {
                if lexer.unsigned()? != VERSION {
                    return Err(IoError::new(
                        IoErrorKind::UnsupportedVersion,
                        "unsupported tensor document version",
                    ));
                }
            }
            DTYPE_FIELD => dtype = Some(super::header::dtype(lexer, state)?),
            SHAPE_FIELD => shape = Some(super::header::shape(lexer, state)?),
            ENCODING_FIELD => {
                let text = state.text(lexer, false)?;
                encoding = Some(match text.as_str() {
                    ENCODING_VALUES => Encoding::Values,
                    ENCODING_HEX => Encoding::Hex,
                    _ => return Err(lexer.number_error("unknown encoding")),
                });
            }
            CODEC_FIELD => codec = Some(super::header::codec(lexer, state)?),
            DATA_FIELD => data = data_array(lexer, decode.take())?,
            METADATA_FIELD => metadata = super::parse::metadata(lexer, state)?,
            REQUIRES_GRAD_FIELD => requires_grad = lexer.boolean()?,
            _ => unreachable!("ROOT_FIELDS has no other member"),
        }
    }

    if unknown || seen & REQUIRED_ROOT != REQUIRED_ROOT {
        return Err(lexer.error("unknown or missing root member"));
    }

    let (Some(dtype), Some(shape), Some(encoding)) = (dtype, shape, encoding) else {
        return Err(lexer.error("missing root member"));
    };

    Ok(Parsed {
        header: Header {
            dtype,
            shape,
            encoding,
            codec,
            requires_grad,
            metadata,
        },
        count: data.0,
        tensor: data.1,
    })
}

fn data_array<R: Read>(
    lexer: &mut Lexer<R>,
    decode: Option<Decode<'_, '_>>,
) -> Result<(usize, Option<Tensor>), IoError> {
    lexer.begin(b'[')?;
    let mut started = true;

    let Some(Decode { session, resolved }) = decode else {
        let mut count = 0usize;
        while lexer.next(&mut started, b']')? {
            lexer.skip()?;
            count += 1;
        }

        return Ok((count, None));
    };

    let mut wire = WireReader {
        lexer,
        token: resolved.token,
        scratch: Vec::new(),
        cursor: 0,
        error: None,
        ended: false,
        started,
    };

    let outcome = session.load(
        (resolved.registration, resolved.header.shape.as_slice()),
        (&mut wire, resolved.wire_bytes),
    );

    let tensor = match outcome {
        Ok((tensor, _)) => tensor,
        Err(failure) => {
            return Err(wire.error.take().unwrap_or_else(|| {
                if wire.ended {
                    IoError::new(
                        IoErrorKind::Integrity,
                        "document changed between passes: fewer elements than preflight",
                    )
                } else {
                    failure
                }
            }));
        }
    };

    if !wire.ended && wire.lexer.next(&mut wire.started, b']')? {
        wire.lexer.skip()?;
        return Err(IoError::new(
            IoErrorKind::Integrity,
            "document changed between passes: more elements than preflight",
        ));
    }

    Ok((resolved.elements, Some(tensor)))
}

struct WireReader<'a, R: Read> {
    lexer: &'a mut Lexer<R>,
    token: Token,
    scratch: Vec<u8>,
    cursor: usize,
    error: Option<IoError>,
    ended: bool,
    started: bool,
}

impl<R: Read> Read for WireReader<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.ended {
            return Ok(0);
        }

        let mut filled = 0;
        while filled < buffer.len() {
            if self.cursor == self.scratch.len() {
                self.scratch.clear();
                self.cursor = 0;

                let outcome = self.lexer.next(&mut self.started, b']').and_then(|more| {
                    if !more {
                        return Ok(false);
                    }
                    super::token::element(self.lexer, self.token, &mut self.scratch)?;
                    Ok(true)
                });

                match outcome {
                    Ok(true) => {}
                    Ok(false) => {
                        self.ended = true;
                        break;
                    }
                    Err(error) => {
                        self.error = Some(error);
                        return Err(io::Error::other("invalid element token"));
                    }
                }
            }

            let count = (self.scratch.len() - self.cursor).min(buffer.len() - filled);
            buffer[filled..filled + count]
                .copy_from_slice(&self.scratch[self.cursor..self.cursor + count]);
            self.cursor += count;
            filled += count;
        }

        Ok(filled)
    }
}

fn pass<'a, R: Read + Seek>(
    reader: &mut R,
    (start, extent): (u64, u64),
    (state, decode): (&mut State, Option<Decode<'a, '_>>),
) -> Result<Parsed, IoError> {
    reader.seek(SeekFrom::Start(start))?;
    let mut lexer = Lexer::new((&mut *reader).take(extent), state.limits);
    root(&mut lexer, state, decode)
        .and_then(|parsed| lexer.end().map(|()| parsed))
        .map_err(|error| {
            if error.kind() == IoErrorKind::MalformedData {
                IoError::malformed(format!("invalid tensor JSON document: {error}"))
            } else {
                error
            }
        })
}

fn resolve<'c>(
    registry: &'c CodecRegistry,
    limits: &Limits,
    (header, count): (Header, usize),
) -> Result<Resolved<'c>, IoError> {
    let (registration, token) = match (&header.dtype, header.encoding, &header.codec) {
        (DtypeField::Builtin(kind), Encoding::Values, None) => {
            let registration = registry.for_dtype(kind.dtype().identity())?;
            if registration.identity() != kind.codec_identity() {
                return Err(IoError::new(
                    IoErrorKind::UnsupportedCodec,
                    "context registry does not bind the built-in wire codec",
                ));
            }
            (registration, Token::Builtin(*kind))
        }
        (DtypeField::Custom { name, version }, Encoding::Hex, Some(codec)) => {
            let registration = registry.resolve(
                (name, version),
                (&codec.name, &codec.version, codec.wire_width),
            )?;
            (registration, Token::Hex(codec.wire_width))
        }
        _ => {
            return Err(IoError::malformed(
                "encoding, dtype form and codec descriptor disagree",
            ));
        }
    };

    if header.requires_grad && !registration.dtype().caps().is_differentiable() {
        return Err(IoError::malformed(
            "requires_grad is true for a dtype that cannot require gradients",
        ));
    }

    limits.check_depth(token.depth())?;
    let extent = limits.tensor_extent(
        &header.shape,
        (registration.dtype(), registration.identity().wire_width),
    )?;

    if extent.elements() != count {
        return Err(IoError::malformed("data length does not match shape"));
    }

    Ok(Resolved {
        header,
        registration,
        token,
        elements: count,
        wire_bytes: extent.wire_bytes(),
    })
}

/// Reads the document starting at the reader's current position through its end.
pub(in crate::io) fn read<R: Read + Seek>(
    mut reader: R,
    context: &LoadContext<'_>,
) -> Result<(Tensor, JsonMetadata), IoError> {
    let start = reader.stream_position()?;
    let extent = reader.seek(SeekFrom::End(0))?.saturating_sub(start);
    let limits = context.limits();

    let admitted = usize::try_from(extent)
        .map_err(|_| exceeded("encoded_bytes", limits.spec().encoded_bytes, extent))?;
    limits.check_document(admitted, (0, 0))?;

    let mut state = State::new(limits);
    let preflight = pass(&mut reader, (start, extent), (&mut state, None))?;
    let resolved = resolve(
        context.registry(),
        &limits,
        (preflight.header, preflight.count),
    )?;

    let reader_limits = Limits::try_new(LimitsSpec {
        encoded_bytes: admitted,
        ..limits.spec()
    })?;

    let mut session = context.session_within(reader_limits);
    let mut state = State::new(session.limits());
    let decode = Decode {
        session: &mut session,
        resolved: &resolved,
    };

    let decoded = pass(&mut reader, (start, extent), (&mut state, Some(decode)))?;
    if decoded.header != resolved.header {
        return Err(IoError::new(
            IoErrorKind::Integrity,
            "document changed between passes: descriptor or metadata differs from preflight",
        ));
    }

    let tensor = decoded
        .tensor
        .expect("a successful decode pass publishes its tensor");
    let tensor = context.restore(tensor, decoded.header.requires_grad)?;
    Ok((tensor, decoded.header.metadata))
}
