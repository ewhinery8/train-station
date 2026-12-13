pub(super) mod read;

use super::{MessageKind, ProtocolLimits, decode_frame, encode_frame, encode_frame_with};
use crate::ValidationErrorKind;

#[test]
fn encode_decode_frame_roundtrip() {
    let payload = b"handshake-ok";
    let encoded = encode_frame(MessageKind::Handshake, payload).expect("encode");
    let (kind, decoded) = decode_frame(&encoded).expect("decode");

    assert_eq!(kind, MessageKind::Handshake);
    assert_eq!(decoded, payload);
}

#[test]
fn truncated_frame_errors() {
    let encoded = encode_frame(MessageKind::Request, b"abcdef").expect("encode");
    let error = decode_frame(&encoded[..encoded.len() - 1]).expect_err("truncated");
    assert_eq!(error.kind(), ValidationErrorKind::Parse);

    let error = decode_frame(&encoded[..3]).expect_err("short length");
    assert_eq!(error.kind(), ValidationErrorKind::Parse);
}

#[test]
fn oversized_and_trailing_frames_error() {
    let limits = ProtocolLimits::new(8);
    let error =
        encode_frame_with(MessageKind::Reply, &[0, 1, 2, 3], limits).expect_err("oversized encode");
    assert_eq!(error.kind(), ValidationErrorKind::Parse);

    let encoded = encode_frame(MessageKind::Error, b"x").expect("encode");
    let mut trailing = encoded.clone();
    trailing.push(0);
    let error = decode_frame(&trailing).expect_err("trailing");
    assert_eq!(error.kind(), ValidationErrorKind::Parse);

    let mut unknown = encode_frame(MessageKind::Reply, b"").expect("encode");
    unknown[4] = 9;
    let error = decode_frame(&unknown).expect_err("version");
    assert_eq!(error.kind(), ValidationErrorKind::Parse);
}
