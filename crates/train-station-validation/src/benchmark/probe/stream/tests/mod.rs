use super::*;

#[test]
fn write_probe_observes_more_than_the_first_byte() {
    let mut buf = vec![0u8; 64];
    let sink = write_bytes(&mut buf);

    assert_ne!(sink, 0);
    assert!(buf.iter().any(|byte| *byte != 0));
}

#[test]
fn map_and_triad_probes_touch_every_output_byte() {
    let source: Vec<u8> = (0..77).collect();
    let second: Vec<u8> = (0..77).map(|value| value ^ 0x5a).collect();
    let mut output = vec![0u8; source.len()];

    xor_bytes(&source, None, &mut output);
    assert_eq!(
        output,
        source.iter().map(|value| value ^ 0xa5).collect::<Vec<_>>()
    );

    xor_bytes(&source, Some(&second), &mut output);
    assert_eq!(output, vec![0x5a; source.len()]);
}

#[test]
fn triad_streams_are_distinct_and_cache_line_aligned() {
    let len = 3_211_264usize;
    let mut left_storage = vec![0x55u8; len + 63];
    let mut right_storage = vec![0xaau8; len + 63];
    let mut output_storage = vec![0u8; len + 63];

    let left = aligned_window(&mut left_storage, len);
    let right = aligned_window(&mut right_storage, len);
    let output = aligned_window(&mut output_storage, len);
    let addresses = [
        left.as_ptr().addr(),
        right.as_ptr().addr(),
        output.as_ptr().addr(),
    ];

    assert!(addresses.iter().all(|address| address % 64 == 0));

    for index in 0..addresses.len() {
        for other in index + 1..addresses.len() {
            assert!(addresses[index].abs_diff(addresses[other]) >= len);
        }
    }

    xor_bytes(left, Some(right), output);
    assert!(output.iter().all(|byte| *byte == 0xff));
}
