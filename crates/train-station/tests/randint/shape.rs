//! Output shapes (scalar, empty, singleton, more than the eight inline dimensions), replay and
//! advance of explicit keys, the exact counter limit and the order of refusals.
use train_station::{ErrorKind, Tensor};

use super::{KEY, SYMMETRIC, definition, key, range, values};

#[test]
fn scalar_and_singleton_shapes_hold_the_first_stream_sample() {
    let first = definition(KEY, SYMMETRIC, 1);
    for shape in [&[][..], &[1], &[1, 1], &[1; 8], &[1; 9], &[1; 20]] {
        let tensor = Tensor::randint(shape, KEY, SYMMETRIC).unwrap();
        assert_eq!(tensor.shape(), shape);
        assert_eq!(tensor.numel(), 1);
        assert_eq!(values(shape, KEY, SYMMETRIC), first, "{shape:?}");
    }
}

#[test]
fn empty_outputs_keep_their_shape_and_reserve_no_counter() {
    let exhausted = key(5, u64::MAX);
    for shape in [
        &[0][..],
        &[3, 0],
        &[0, 3],
        &[2, 0, 5],
        &[1, 1, 1, 1, 1, 1, 1, 1, 0],
    ] {
        for state in [KEY, exhausted] {
            let tensor = Tensor::randint(shape, state, SYMMETRIC).unwrap();
            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.numel(), 0);
            assert!(tensor.to_vec::<i64>().unwrap().is_empty());
        }
    }
}

#[test]
fn heap_rank_outputs_are_the_row_major_prefix_of_the_rank_one_stream() {
    let bounds = range(-1_000_003, 999_983);

    // Eight dimensions is the inline limit; nine and seventeen spill to heap metadata. The
    // seventeen-dimension output is above the parallel partition threshold.
    for shape in [
        vec![2; 8],
        vec![2; 9],
        vec![2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
        vec![2; 17],
    ] {
        let count = shape.iter().product::<usize>();
        let tensor = Tensor::randint(&shape, KEY, bounds).unwrap();
        assert_eq!(tensor.shape(), shape);
        assert_eq!(values(&shape, KEY, bounds), definition(KEY, bounds, count));
        assert_eq!(values(&shape, KEY, bounds), values(&[count], KEY, bounds));
    }
}

#[test]
fn replay_is_exact_and_advance_shifts_the_logical_sample() {
    let bounds = range(-50, 51);
    let whole = values(&[300], KEY, bounds);
    assert_eq!(whole, values(&[300], KEY, bounds));

    // `advance(k)` moves the first sample to logical sample `k`, and advances compose.
    let shifted = KEY.advance(31).unwrap();
    assert_eq!(shifted, key(KEY.seed(), KEY.counter() + 31));
    assert_eq!(values(&[200], shifted, bounds), whole[31..231]);
    let composed = KEY.advance(10).unwrap().advance(21).unwrap();
    assert_eq!(composed, shifted);
    assert_eq!(KEY.advance(0).unwrap(), KEY);

    // Seed and counter are distinct coordinates: swapping them changes the stream.
    let swapped = key(KEY.counter(), KEY.seed());
    assert_ne!(values(&[64], swapped, bounds), whole[..64]);
    assert_ne!(values(&[64], key(24, 7), bounds), whole[..64]);
    assert_ne!(values(&[64], key(23, 8), bounds), whole[..64]);
}

#[test]
fn counter_limit_is_exact_and_empty_output_is_never_refused() {
    let count = 5usize;

    // Reserving `count` samples must leave the next coordinate representable: the last accepted
    // key draws counters `u64::MAX - 5 ..= u64::MAX - 1`, and the next key would be `u64::MAX`.
    // A sample uses one coordinate whatever the number of retries it needs.
    let last = key(77, u64::MAX - count as u64);
    assert_eq!(
        values(&[count], last, SYMMETRIC),
        definition(last, SYMMETRIC, count)
    );
    assert_eq!(last.advance(count as u64).unwrap().counter(), u64::MAX);

    for counter in [last.counter() + 1, last.counter() + 2, u64::MAX] {
        let state = (last).with_counter(counter);
        let error = Tensor::randint(&[count], state, SYMMETRIC).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Shape, "{counter}");
    }

    // One sample at `u64::MAX - 1` is accepted; at `u64::MAX` (or two samples at `MAX - 1`) it
    // is refused. An empty output reserves nothing, so no counter refuses it.
    assert!(Tensor::randint(&[1], key(77, u64::MAX - 1), SYMMETRIC).is_ok());
    assert!(Tensor::randint(&[1], key(77, u64::MAX), SYMMETRIC).is_err());
    assert!(Tensor::randint(&[2], key(77, u64::MAX - 1), SYMMETRIC).is_err());
    assert_eq!(
        Tensor::randint(&[0], key(77, u64::MAX), SYMMETRIC)
            .unwrap()
            .numel(),
        0
    );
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
fn every_range_with_low_not_below_high_is_refused_even_for_an_empty_output() {
    let exhausted = key(1, u64::MAX);
    let overflowing = [usize::MAX, 2];
    let reversed = [
        range(0, 0),
        range(5, 5),
        range(-3, -4),
        range(1, 0),
        range(i64::MIN, i64::MIN),
        range(i64::MAX, i64::MAX),
        range(i64::MAX, i64::MIN),
        range(0, i64::MIN),
        range(i64::MAX, 0),
    ];
    for bounds in reversed {
        for shape in [&overflowing[..], &[0], &[3, 0], &[], &[4]] {
            for state in [KEY, exhausted] {
                let error = Tensor::randint(shape, state, bounds).err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{bounds:?} {shape:?}");
            }
        }
    }

    // The smallest valid ranges, at the extreme endpoints, are accepted.
    for bounds in [
        range(i64::MIN, i64::MIN + 1),
        range(i64::MAX - 1, i64::MAX),
        range(-1, 0),
        range(0, 1),
    ] {
        assert_eq!(
            values(&[3], KEY, bounds),
            vec![bounds.low(); 3],
            "{bounds:?}"
        );
    }
}

#[test]
fn refusals_come_in_order_range_then_layout_then_counter() {
    let exhausted = key(1, u64::MAX);
    let overflowing = [usize::MAX, 2];

    // With a valid range, a shape the layout cannot address is a Layout error before the counter
    // is looked at.
    for state in [KEY, exhausted] {
        let error = Tensor::randint(&overflowing, state, SYMMETRIC)
            .err()
            .unwrap();
        assert_eq!(error.kind(), ErrorKind::Layout);
    }

    let error = Tensor::randint(&[usize::MAX], KEY, SYMMETRIC)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Layout);

    // Finally the counter: an addressable output that exhausts it is Shape.
    let error = Tensor::randint(&[1_000], key(1, u64::MAX - 5), SYMMETRIC)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
}

#[test]
fn the_unaddressable_count_boundary_sits_at_eight_byte_elements() {
    // An exhausted counter distinguishes the two refusals without allocating: a layout the
    // stride-8 element can address reaches the counter check (Shape), one it cannot is Layout.
    // The boundary is `usize::MAX / 8 = 2^61 - 1` elements (uniform's 4-byte stride allows 2^62 - 1).
    let exhausted = key(1, u64::MAX);
    let largest = usize::MAX / 8;
    assert_eq!(largest, (1 << 61) - 1);

    for shape in [vec![largest], vec![largest, 1]] {
        let error = Tensor::randint(&shape, exhausted, SYMMETRIC).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Shape, "{shape:?}");
    }

    // `[1, largest]` is refused too: the shared layout rule needs the outer byte stride
    // `8 * largest = 2^64 - 8` to fit `isize`, even for a unit axis.
    for shape in [
        vec![largest + 1],
        vec![1, largest],
        vec![1, largest + 1],
        vec![2, (largest + 1).div_ceil(2)],
        vec![1 << 31, 1 << 30],
    ] {
        let error = Tensor::randint(&shape, exhausted, SYMMETRIC).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Layout, "{shape:?}");
    }
}
