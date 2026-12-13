use super::*;

fn bytes(values: &[u8]) -> Elements {
    values.iter().map(|value| vec![*value]).collect()
}

#[test]
fn expectations_match_hand_worked_cases() {
    let source = bytes(&[0, 1, 2, 3, 4, 5]);
    // [[0 1 2] [3 4 5]] gathered along dim 0 with [[1 0 1]] is [3 1 5].
    assert_eq!(
        gather(0, (&[2, 3], &source), (&[1, 3], &[1, 0, 1])),
        bytes(&[3, 1, 5])
    );
    let (shape, picked) = index_select(1, (&[2, 3], &source), &[2, 2, 0]);
    assert_eq!((shape, picked), (vec![2, 3], bytes(&[2, 2, 0, 5, 5, 3])));
    assert_eq!(
        masked_select((&[2, 3], &source), (&[3], &[true, false, true])),
        bytes(&[0, 2, 3, 5])
    );
    // The last of two writes to a slot wins.
    assert_eq!(
        scatter(
            0,
            (&[3], &bytes(&[9, 9, 9])),
            (&[3], &[1, 1, 0]),
            (&[3], &bytes(&[1, 2, 3]))
        ),
        bytes(&[3, 2, 9])
    );
    assert_eq!(
        masked_scatter(
            (&[4], &bytes(&[0, 0, 0, 0])),
            (&[4], &[false, true, true, false]),
            &bytes(&[7, 8, 9])
        ),
        bytes(&[0, 7, 8, 0])
    );
    let (shape, joined) = join(
        1,
        &[(&[2, 1], &bytes(&[1, 2])), (&[2, 2], &bytes(&[3, 4, 5, 6]))],
        false,
    );
    assert_eq!((shape, joined), (vec![2, 3], bytes(&[1, 3, 4, 2, 5, 6])));
    let (shape, stacked) = join(1, &[(&[2], &bytes(&[1, 2])), (&[2], &bytes(&[3, 4]))], true);
    assert_eq!((shape, stacked), (vec![2, 2], bytes(&[1, 3, 2, 4])));

    let dest = bytes(&[0; 6]);
    let specs = [
        Spec::Index(1),
        Spec::Slice {
            start: 0,
            end: 3,
            step: 2,
        },
    ];

    assert_eq!(
        set_index((&[2, 3], &dest), &specs, &bytes(&[8, 9])),
        bytes(&[0, 0, 0, 8, 0, 9])
    );
}
