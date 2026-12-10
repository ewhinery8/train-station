use super::super::{MessageKind, ProtocolLimits, encode_frame, read_frame, read_frame_with};
#[test]
fn reads_one_frame_without_consuming_next_and_enforces_allocation_limit() {
    let first = encode_frame(MessageKind::Request, b"abc").unwrap();
    let second = encode_frame(MessageKind::Reply, b"def").unwrap();
    let joined = [first.clone(), second].concat();
    let mut reader = joined.as_slice();

    assert_eq!(
        read_frame(&mut reader).unwrap(),
        (MessageKind::Request, b"abc".to_vec())
    );
    assert_eq!(
        read_frame(&mut reader).unwrap(),
        (MessageKind::Reply, b"def".to_vec())
    );
    assert!(reader.is_empty());
    assert!(
        read_frame_with(
            &mut first.as_slice(),
            ProtocolLimits::DEFAULT.with_max_decoded_alloc(2)
        )
        .is_err()
    );
}
