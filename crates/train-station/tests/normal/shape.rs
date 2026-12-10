//! Output shapes (scalar, empty, singleton, more than the eight inline dimensions), replay and
//! advance of explicit keys, the exact counter limit and the order of refusals.
use train_station::{ErrorKind, Tensor};

use super::{KEY, UNIT, bits, definition, key, of, pair};

#[test]
fn scalar_and_singleton_shapes_hold_the_first_stream_sample() {
    let first = of(&definition(KEY, UNIT, 1));
    for shape in [&[][..], &[1], &[1, 1], &[1; 8], &[1; 9], &[1; 20]] {
        let tensor = Tensor::normal(shape, KEY, UNIT).unwrap();
        assert_eq!(tensor.shape(), shape);
        assert_eq!(tensor.numel(), 1);
        assert_eq!(bits(shape, KEY, UNIT), first, "{shape:?}");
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
            let tensor = Tensor::normal(shape, state, UNIT).unwrap();
            assert_eq!(tensor.shape(), shape);
            assert_eq!(tensor.numel(), 0);
            assert!(tensor.to_vec::<f32>().unwrap().is_empty());
        }
    }
}

#[test]
fn heap_rank_outputs_are_the_row_major_prefix_of_the_rank_one_stream() {
    let dist = pair(-3.0, 6.0);

    // Eight dimensions is the inline limit; nine and seventeen spill to heap metadata. The
    // seventeen-dimension output is above the parallel partition threshold.
    for shape in [
        vec![2; 8],
        vec![2; 9],
        vec![2, 1, 1, 1, 1, 1, 1, 1, 1, 3],
        vec![2; 17],
    ] {
        let count = shape.iter().product::<usize>();
        let tensor = Tensor::normal(&shape, KEY, dist).unwrap();
        assert_eq!(tensor.shape(), shape);
        assert_eq!(bits(&shape, KEY, dist), of(&definition(KEY, dist, count)));
        assert_eq!(bits(&shape, KEY, dist), bits(&[count], KEY, dist));
    }
}

#[test]
fn replay_is_exact_and_advance_shifts_the_logical_sample() {
    let dist = pair(0.5, 4.0);
    let whole = bits(&[300], KEY, dist);
    assert_eq!(whole, bits(&[300], KEY, dist));

    // `advance(k)` moves the first sample to logical sample `k`, and advances compose.
    let shifted = KEY.advance(31).unwrap();
    assert_eq!(shifted, key(KEY.seed(), KEY.counter() + 31));
    assert_eq!(bits(&[200], shifted, dist), whole[31..231]);
    let composed = KEY.advance(10).unwrap().advance(21).unwrap();
    assert_eq!(composed, shifted);
    assert_eq!(KEY.advance(0).unwrap(), KEY);

    // Seed and counter are distinct coordinates: swapping them changes the stream.
    let swapped = key(KEY.counter(), KEY.seed());
    assert_ne!(bits(&[64], swapped, dist), whole[..64]);
    assert_ne!(bits(&[64], key(24, 7), dist), whole[..64]);
    assert_ne!(bits(&[64], key(23, 8), dist), whole[..64]);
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
fn counter_limit_is_exact_and_empty_output_is_never_refused() {
    let count = 5usize;

    // Reserving `count` samples must leave the next coordinate representable: the last accepted
    // key draws counters `u64::MAX - 5 ..= u64::MAX - 1`, and the next key would be `u64::MAX`.
    // A sample uses one coordinate (two substream words), not two.
    let last = key(77, u64::MAX - count as u64);
    assert_eq!(
        bits(&[count], last, UNIT),
        of(&definition(last, UNIT, count))
    );
    assert_eq!(last.advance(count as u64).unwrap().counter(), u64::MAX);

    for counter in [last.counter() + 1, last.counter() + 2, u64::MAX] {
        let state = (last).with_counter(counter);
        let error = Tensor::normal(&[count], state, UNIT).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Shape, "{counter}");
    }

    // One sample at `u64::MAX - 1` is accepted; at `u64::MAX` (or two samples at `MAX - 1`) it
    // is refused. An empty output reserves nothing, so no counter refuses it.
    assert!(Tensor::normal(&[1], key(77, u64::MAX - 1), UNIT).is_ok());
    assert!(Tensor::normal(&[1], key(77, u64::MAX), UNIT).is_err());
    assert!(Tensor::normal(&[2], key(77, u64::MAX - 1), UNIT).is_err());
    assert_eq!(
        Tensor::normal(&[0], key(77, u64::MAX), UNIT)
            .unwrap()
            .numel(),
        0
    );
}

#[test]
fn refusals_come_in_order_distribution_then_layout_then_counter() {
    let exhausted = key(1, u64::MAX);
    let overflowing = [usize::MAX, 2];
    let nan_scale = pair(0.0, f32::NAN);
    let infinite_loc = pair(f32::INFINITY, 1.0);

    // A bad distribution is refused first, even for an unaddressable or empty output.
    for dist in [nan_scale, infinite_loc] {
        for shape in [&overflowing[..], &[0], &[4]] {
            for state in [KEY, exhausted] {
                let error = Tensor::normal(shape, state, dist).err().unwrap();
                assert_eq!(error.kind(), ErrorKind::Shape, "{shape:?}");
            }
        }
    }

    // With a valid distribution, a shape the layout cannot address is a Layout error before the
    // counter is looked at.
    for state in [KEY, exhausted] {
        let error = Tensor::normal(&overflowing, state, UNIT).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Layout);
    }

    let error = Tensor::normal(&[usize::MAX], KEY, UNIT).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Layout);

    // Finally the counter: an addressable output that exhausts it is Shape.
    let error = Tensor::normal(&[1_000], key(1, u64::MAX - 5), UNIT)
        .err()
        .unwrap();
    assert_eq!(error.kind(), ErrorKind::Shape);
}
