//! `transfer`: tracked refusal, immutable snapshot, placement and failure state.
use std::fmt::Debug;

use train_station::Transfer;
use train_station::runtime::CPU_DEVICE;

use crate::common::*;
use crate::each_dtype;

fn check_round_trip<T: Element + PartialEq + Debug>(dtype: &Dtype) {
    let label = format!("{:?}", dtype.identity());
    for shape in [&[][..], &[0], &[2, 0, 3], &[5], &[2, 3]] {
        let source = base(shape, dtype);
        let packet = source.transfer().unwrap();
        assert!(is(packet.dtype(), dtype), "{label} {shape:?}");
        assert_eq!(packet.layout().shape(), shape, "{label}");
        assert_eq!(packet.device().identity(), CPU_DEVICE, "{label}");

        let received = packet.receive().unwrap();
        assert!(is(received.dtype(), dtype), "{label} {shape:?}");
        assert_eq!(received.device().identity(), CPU_DEVICE, "{label}");

        // Untracked: it can be handed off again.
        assert!(received.transfer().is_ok(), "{label}");
        assert_eq!(
            received.to_vec::<T>().unwrap(),
            source.to_vec::<T>().unwrap(),
            "{label} {shape:?}"
        );
    }
}

#[test]
fn every_dtype_round_trips_through_a_packet_with_its_placement() {
    each_dtype!(check_round_trip);
}

#[test]
fn views_keep_their_logical_values_in_the_packet() {
    let matrix = base(&[3, 4], &F32_DTYPE);
    let logical = values(&matrix);
    let transposed = matrix.transpose(0, 1).unwrap();
    let columns = matrix.narrow(1, 1, 2).unwrap();
    let rows = matrix.narrow(0, 1, 2).unwrap();
    let broadcast = plain(&[1.0, 2.0]).expand(&[3, 2]).unwrap();
    let selected = matrix.select(0, 2).unwrap();

    for view in [&transposed, &columns, &rows, &broadcast, &selected] {
        let received = view.transfer().unwrap().receive().unwrap();
        assert_eq!(received.shape(), view.shape());
        assert_eq!(values(&received), values(view));
    }

    assert_eq!(values(&selected), logical[8..12]);
    assert_eq!(values(&matrix), logical);
}

#[test]
fn a_tracked_tensor_is_refused_in_every_recording_mode_and_detach_is_the_way_out() {
    let leaf = plain(&[1.0, 2.0]).requires_grad(true).unwrap();
    let hidden = leaf.square().unwrap();

    for tracked in [&leaf, &hidden] {
        assert_eq!(kind(tracked.transfer()), ErrorKind::Transfer);
    }
    {
        let _guard = no_grad();
        assert_eq!(kind(leaf.transfer()), ErrorKind::Transfer);
    }

    let packet = hidden.detach().transfer().unwrap();
    let received = packet.receive().unwrap();
    assert_eq!(values(&received), [1.0, 4.0]);

    // The received tensor is a new, independent leaf: the source gradient is untouched.
    let fresh = received.requires_grad(true).unwrap();
    fresh.sum().unwrap().backward().unwrap();
    assert_eq!(values(&fresh.grad().unwrap()), [1.0, 1.0]);
    assert!(leaf.grad().is_none());
}

#[test]
fn a_packet_is_a_snapshot_whatever_happens_to_the_source_or_a_receiver() {
    let mut source = plain(&[1.0, 2.0, 3.0]);
    let packet = source.transfer().unwrap();
    let mut first = packet.receive().unwrap();
    let second = packet.receive().unwrap();

    let _guard = no_grad();
    source
        .host_write::<f32, _>(|slice| slice.fill(0.0))
        .unwrap();
    first.host_write::<f32, _>(|slice| slice[1] = 9.0).unwrap();

    assert_eq!(values(&first), [1.0, 9.0, 3.0]);
    assert_eq!(values(&second), [1.0, 2.0, 3.0]);
    assert_eq!(values(&packet.receive().unwrap()), [1.0, 2.0, 3.0]);
    assert_eq!(values(&source), [0.0; 3]);
}

#[test]
fn a_packet_crosses_threads_and_clones_share_one_snapshot() {
    let packet = plain(&[4.0, 5.0])
        .add(&plain(&[1.0, 1.0]))
        .unwrap()
        .transfer()
        .unwrap();
    let copy: Transfer = packet.clone();

    let from_thread = std::thread::spawn(move || values(&copy.receive().unwrap()))
        .join()
        .unwrap();

    assert_eq!(from_thread, [5.0, 6.0]);
    assert_eq!(values(&packet.receive().unwrap()), [5.0, 6.0]);
}

#[test]
fn a_failing_deferred_value_yields_no_packet_and_fails_the_same_way_again() {
    let indices = Tensor::from_slice(&[2i64]).unwrap();
    let invalid = Tensor::ones(&[2]).unwrap().gather(0, &indices).unwrap();

    assert_eq!(kind(invalid.transfer()), ErrorKind::Index);
    assert_eq!(kind(invalid.transfer()), ErrorKind::Index);
    assert_eq!(kind(invalid.to_vec::<f32>()), ErrorKind::Index);
}
