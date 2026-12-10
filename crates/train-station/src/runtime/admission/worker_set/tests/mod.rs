use super::WorkerSet;

fn set(indices: &[usize]) -> WorkerSet {
    let mut set = WorkerSet::empty();
    for &index in indices {
        assert!(set.insert(index));
    }
    set
}

#[test]
fn walks_members_in_ascending_order_across_words() {
    let members = [0usize, 1, 5, 63, 64, 100, 127, 128, 191, 192, 255];
    let all = set(&members);

    assert_eq!(all.iter().collect::<Vec<_>>(), members);
    assert_eq!(all.count(), members.len());
    assert_eq!(WorkerSet::empty().iter().next(), None);
    assert_eq!(set(&[255]).iter().collect::<Vec<_>>(), [255]);
}

#[test]
fn prefix_keeps_the_lowest_members() {
    let all = set(&[3, 63, 64, 200]);

    assert_eq!(all.prefix(0), WorkerSet::empty());
    assert_eq!(all.prefix(2), set(&[3, 63]));
    assert_eq!(all.prefix(9), all);
}

#[cfg(feature = "parallel")]
#[test]
fn without_first_drops_the_lowest_member() {
    let all = set(&[3, 63, 64, 200]);

    assert_eq!(all.without_first(), set(&[63, 64, 200]));
    assert_eq!(set(&[64]).without_first(), WorkerSet::empty());
    assert_eq!(WorkerSet::empty().without_first(), WorkerSet::empty());
}
