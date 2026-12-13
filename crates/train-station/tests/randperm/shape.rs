//! Empty, singleton and two-element outputs, replay and advance of explicit keys, the exact
//! counter limit (`n - 1` reserved counters) and the order of refusals.
use train_station::{ErrorKind, Tensor};

use super::{KEY, definition, key, values};

#[test]
fn empty_and_singleton_outputs_reserve_no_counter() {
    // `n = 0` and `n = 1` make no decision, so even the last representable counter is accepted.
    for state in [KEY, key(5, u64::MAX), key(0, u64::MAX)] {
        let empty = Tensor::randperm(0, state).unwrap();
        assert_eq!(empty.shape(), &[0]);
        assert_eq!(empty.numel(), 0);
        assert!(empty.to_vec::<i64>().unwrap().is_empty());

        let single = Tensor::randperm(1, state).unwrap();
        assert_eq!(single.shape(), &[1]);
        assert_eq!(single.to_vec::<i64>().unwrap(), vec![0]);
    }
}

#[test]
fn two_elements_make_one_decision_on_the_first_counter() {
    // One decision, bound 2, word index `counter` (not `counter + n - 1`): the swap partner is
    // the parity of the accepted word, and both outcomes occur.
    let (mut identity, mut swapped) = (0, 0);
    for seed in 0..400 {
        let state = key(seed, 11);
        let output = values(2, state);
        let partner = super::stream_word(seed, 11, 0) % 2;
        assert_eq!(output, if partner == 0 { vec![1, 0] } else { vec![0, 1] });
        assert_eq!(output, definition(state, 2));
        if output == [0, 1] {
            identity += 1;
        } else {
            swapped += 1;
        }
    }

    // 400 fair draws: each outcome lies within seven standard errors (sd 10) of 200.
    assert!((130..=270).contains(&identity), "{identity}");
    assert_eq!(identity + swapped, 400);
}

#[test]
fn replay_is_exact_and_advance_shifts_the_decision_coordinates() {
    let whole = values(300, KEY);
    assert_eq!(whole, values(300, KEY));

    // Decision `d` of a shifted key is decision `d + k` of the original, and advances compose.
    let shifted = KEY.advance(31).unwrap();
    assert_eq!(shifted, key(KEY.seed(), KEY.counter() + 31));
    assert_eq!(
        values(200, shifted),
        super::shuffle(200, |decision, bound| super::pick(
            KEY.seed(),
            KEY.counter() + 31 + decision,
            bound
        )
        .0)
    );
    let composed = KEY.advance(10).unwrap().advance(21).unwrap();
    assert_eq!(composed, shifted);
    assert_eq!(KEY.advance(0).unwrap(), KEY);

    // Advancing by the `n - 1` reserved counters gives the next unused coordinate.
    let next = KEY.advance(299).unwrap();
    assert_eq!(values(300, next), definition(next, 300));
    assert_ne!(values(300, next), whole);

    // Seed and counter are distinct coordinates: swapping them changes the permutation.
    assert_ne!(values(64, key(KEY.counter(), KEY.seed())), values(64, KEY));
    assert_ne!(values(64, key(24, 7)), values(64, KEY));
    assert_ne!(values(64, key(23, 8)), values(64, KEY));
}

#[test]
fn counter_limit_reserves_exactly_n_minus_one_samples() {
    for count in [2usize, 3, 5, 9, 100] {
        let reserved = count as u64 - 1;
        let last = key(77, u64::MAX - reserved);
        assert_eq!(values(count, last), definition(last, count), "n={count}");
        assert_eq!(last.advance(reserved).unwrap().counter(), u64::MAX);
        let beyond = [
            last.counter() + 1,
            last.counter().saturating_add(2),
            u64::MAX,
        ];
        for counter in beyond {
            let state = (last).with_counter(counter);
            let error = Tensor::randperm(count, state).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Shape, "n={count} {counter}");
        }
    }

    // Two elements need counter `MAX - 1` or lower; three need `MAX - 2` or lower.
    assert!(Tensor::randperm(2, key(77, u64::MAX - 1)).is_ok());
    assert!(Tensor::randperm(2, key(77, u64::MAX)).is_err());
    assert!(Tensor::randperm(3, key(77, u64::MAX - 2)).is_ok());
    assert!(Tensor::randperm(3, key(77, u64::MAX - 1)).is_err());
}

#[test]
fn advance_refuses_exhaustion_without_changing_the_key() {
    let state = key(9, u64::MAX - 3);
    assert_eq!(state.advance(3).unwrap(), key(9, u64::MAX));
    let error = state.advance(4).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
    assert_eq!(state, key(9, u64::MAX - 3));
}

#[test]
fn refusals_come_in_order_i64_range_then_layout_then_counter() {
    let exhausted = key(1, u64::MAX);
    let beyond_i64 = i64::MAX as usize + 1;
    // Beyond `i64::MAX` is Shape even though the layout would also refuse it: checked first.
    for count in [beyond_i64, usize::MAX, usize::MAX - 1] {
        for state in [KEY, exhausted] {
            let error = Tensor::randperm(count, state).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Shape, "{count}");
        }
    }
    // Within `i64` but unaddressable: Layout, before the counter is looked at.
    for count in [i64::MAX as usize, 1 << 62, 1 << 61] {
        for state in [KEY, exhausted] {
            let error = Tensor::randperm(count, state).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::Layout, "{count}");
        }
    }
    // Finally the counter: an addressable output that exhausts it is Shape.
    let error = Tensor::randperm(1_000, key(1, u64::MAX - 5)).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn the_unaddressable_count_boundary_sits_at_eight_byte_elements() {
    // An exhausted counter distinguishes the two refusals without allocating: a layout the
    // stride-8 element can address reaches the counter check (Shape), one it cannot is Layout.
    // The boundary is `usize::MAX / 8 = 2^61 - 1` elements, as for randint.
    let exhausted = key(1, u64::MAX);
    let largest = usize::MAX / 8;
    assert_eq!(largest, (1 << 61) - 1);
    let error = Tensor::randperm(largest, exhausted).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
    for count in [largest + 1, largest + 2, 1 << 62] {
        let error = Tensor::randperm(count, exhausted).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Layout, "{count}");
    }
}
