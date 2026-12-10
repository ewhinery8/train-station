//! Document codec helpers; expected wire bytes remain literals or committed goldens.
#![allow(dead_code)] // Each integration target uses a subset.

use train_station::io::{JsonFormat, JsonValue, Limits};

pub fn parse(bytes: impl AsRef<[u8]>) -> JsonValue {
    JsonValue::read(bytes.as_ref(), Limits::default()).unwrap()
}

pub fn encode(value: &JsonValue, format: JsonFormat) -> Vec<u8> {
    let mut bytes = Vec::new();
    value.write(&mut bytes, format).unwrap();
    bytes
}

pub fn quote(text: &str) -> String {
    String::from_utf8(encode(&JsonValue::from(text), JsonFormat::Compact)).unwrap()
}
