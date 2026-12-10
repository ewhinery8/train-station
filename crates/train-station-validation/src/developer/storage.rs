//! Completed host snapshot and wire export probes; no equivalent native owner contract.
use std::io::Write;

use train_station::io::{CodecRegistry, Limits};
use train_station::{Tensor, TensorBuilder};

use crate::contract::operation_error;
use crate::developer::binary::ObservedWriter;
use crate::report::bundle::io_error;
use crate::{ValidationError, ValidationErrorKind};

const CHUNK_ELEMENTS: usize = (64 << 10) / size_of::<f32>();

pub(crate) fn apply(input: &Tensor, mode: u32) -> Result<Tensor, ValidationError> {
    match mode {
        0 => Tensor::from_iter(
            input.to_vec::<f32>().map_err(operation_error)?,
            input.shape(),
        )
        .map_err(operation_error),
        1 => snapshot(input).map_err(operation_error),
        2 | 3 => {
            let mut writer = ObservedWriter;

            if mode == 2 {
                let values = input.to_vec::<f32>().map_err(operation_error)?;
                if cfg!(target_endian = "little") {
                    // SAFETY: f32 has no padding, every Vec element is initialized,
                    // and its little-endian native representation is the wire format.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            values.as_ptr().cast::<u8>(),
                            size_of_val(values.as_slice()),
                        )
                    };
                    for chunk in bytes.chunks(64 << 10) {
                        writer.write_all(chunk).map_err(io_error)?;
                    }
                } else {
                    let mut bytes = Vec::with_capacity(64 << 10);
                    for chunk in values.chunks(CHUNK_ELEMENTS) {
                        bytes.clear();
                        bytes.extend(chunk.iter().flat_map(|value| value.to_le_bytes()));
                        writer.write_all(&bytes).map_err(io_error)?;
                    }
                }
            } else {
                CodecRegistry::builtins()
                    .for_dtype(input.dtype().identity())
                    .and_then(|codec| codec.encode(input, (&mut writer, Limits::default())))
                    .map_err(|error| {
                        ValidationError::new(ValidationErrorKind::Codec, error.to_string())
                    })?;
            }

            Ok(input.clone())
        }
        _ => Err(ValidationError::new(
            ValidationErrorKind::Setup,
            "unknown storage probe mode",
        )),
    }
}

fn snapshot(input: &Tensor) -> Result<Tensor, train_station::TensorError> {
    let runtime = train_station::default_runtime()?;
    let mut builder = TensorBuilder::<f32>::try_new(&runtime, input.shape())?;

    if input.layout().is_contiguous() {
        let host = input.host_read::<f32>()?;
        for chunk in host.as_ref().chunks(CHUNK_ELEMENTS) {
            builder.extend(chunk)?;
        }
    } else {
        let mut values = input.logical_elements::<f32>()?;
        let mut chunk = Vec::with_capacity(CHUNK_ELEMENTS.min(values.len()));
        while values.len() != 0 {
            chunk.clear();
            chunk.extend(values.by_ref().take(CHUNK_ELEMENTS));
            builder.extend(&chunk)?;
        }
    }

    builder.finish()
}

#[cfg(test)]
mod tests;
