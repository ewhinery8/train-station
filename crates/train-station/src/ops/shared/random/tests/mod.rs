use super::*;
#[test]
fn rejection_is_unbiased_and_exhaustion_is_explicit() {
    // 2^64 mod 10 = 6: the short first block must be rejected, never reduced modulo.
    assert_eq!(
        bounded(10, |retry| if retry == 0 { 5 } else { 16 }).unwrap(),
        6
    );
    assert_eq!(bounded(10, |_| 0).unwrap_err().kind(), ErrorKind::Execution);
    assert_eq!(
        bounded(u64::MAX, |retry| if retry == 0 { 0 } else { u64::MAX - 1 }).unwrap(),
        u64::MAX - 1
    );
    assert_eq!(bounded(1, |_| 0).unwrap(), 0);
    // Exhaustively enumerate a small word population independently: rejection of
    // 0..6 in an 8-bit analogue leaves exactly 25 representatives per residue.

    let mut counts = [0; 10];
    for value in 6u16..256 {
        counts[usize::from(value % 10)] += 1;
    }
    assert_eq!(counts, [25; 10]);
}

#[test]
fn zero_words_and_literal_stream_identity() {
    assert_eq!(
        word(
            GeneratorState {
                seed: 0,
                counter: 0
            },
            0,
            0
        ),
        0
    );
    assert_eq!(
        word(
            GeneratorState {
                seed: 0,
                counter: 0
            },
            1,
            0
        ),
        0xe220a8397b1dcdaf
    );
    let key = GeneratorState {
        seed: 23,
        counter: 17,
    };
    assert_eq!(word(key, 101, 7), word(key.advance(101).unwrap(), 0, 7));
    assert!(
        GeneratorState {
            seed: 0,
            counter: u64::MAX
        }
        .advance(1)
        .is_err()
    );
    let positive = RandomAttributes::new(
        &[2, 3],
        key,
        (
            Distribution {
                loc: 0.0,
                scale: 1.0,
            },
            true,
        ),
    )
    .unwrap();
    let negative = RandomAttributes::new(
        &[2, 3],
        key,
        (
            Distribution {
                loc: -0.0,
                scale: 1.0,
            },
            true,
        ),
    )
    .unwrap();
    assert_ne!(positive.key(), negative.key());
    assert_ne!(
        positive.key(),
        RandomAttributes::new(&[6], key, (positive.distribution, true))
            .unwrap()
            .key()
    );
}
