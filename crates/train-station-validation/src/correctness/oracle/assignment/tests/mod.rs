use super::{Source, sources};

fn words(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

#[test]
fn markers_follow_the_region_and_broadcast_the_value() {
    // x[1:3] = value, then a row broadcast over a 2 x 2 column window.
    let region = sources((&[4], &[2]), &words(&[1, 1, 1, 3, 1])).unwrap();
    assert_eq!(
        region,
        [
            Source::Dest(0),
            Source::Value(0),
            Source::Value(1),
            Source::Dest(3)
        ]
    );

    let omitted = i64::MIN;
    let broadcast = sources(
        (&[2, 3], &[2]),
        &words(&[2, 1, omitted, omitted, 1, 1, 1, omitted, 1]),
    )
    .unwrap();

    assert_eq!(
        broadcast,
        [
            Source::Dest(0),
            Source::Value(0),
            Source::Value(1),
            Source::Dest(3),
            Source::Value(0),
            Source::Value(1)
        ]
    );

    assert!(sources((&[4], &[3]), &words(&[1, 1, 1, 3, 1])).is_none());
}
