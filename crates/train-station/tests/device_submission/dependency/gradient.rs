//! Pending peer-transfer VJP and transactional failure through public APIs.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::{BackwardOptions, ErrorKind, Tensor};

use super::{Control, OTHER, chain, input, runtime};

#[test]
fn pending_peer_transfer_preserves_seed_bits_and_failed_pass_publishes_nothing() {
    for fail in [false, true] {
        let control = Control::new();
        control.jobs[0].failed.store(fail, Ordering::Release);
        let (runtime, device, state) = runtime(&control, true);
        let other = *runtime.catalog().lookup_device(OTHER).unwrap();
        let leaf = chain(&input(&runtime, &device), 0)
            .requires_grad(true)
            .unwrap();
        let peer = leaf.to_device(&other).unwrap();

        assert!(control.jobs[96].submitted.is_open());
        assert!(!control.jobs[0].done.is_open());

        let seed_bits = [
            0.25f32.to_bits(),
            (-0.5f32).to_bits(),
            1,
            (-0.0f32).to_bits(),
        ];
        let seed =
            runtime.enter(|| Tensor::from_iter(seed_bits.map(f32::from_bits), &[4]).unwrap());

        let release = Arc::clone(&control);
        let observer = std::thread::spawn(move || {
            release.jobs[96].observed.wait();
            assert!(!release.jobs[0].done.is_open());
            release.jobs[0].release.open();
        });

        if fail {
            let foreign_seed = seed.to_device(&other).unwrap();
            drop(seed);
            assert_eq!(
                peer.backward_with(
                    BackwardOptions::new()
                        .with_seed(foreign_seed)
                        .with_retain(false)
                )
                .err()
                .unwrap()
                .kind(),
                ErrorKind::Execution
            );
            assert!(leaf.grad().is_none());
        } else {
            let output = peer.to_device(runtime.cpu_device().unwrap()).unwrap();
            output
                .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
                .unwrap();
            assert_eq!(
                leaf.grad()
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
                seed_bits
            );
        }

        observer.join().unwrap();
        drop((peer, leaf, runtime));
        assert_eq!(control.alive_code.load(Ordering::SeqCst), 0);
        assert_eq!(
            state.allocated.load(Ordering::SeqCst),
            state.freed.load(Ordering::SeqCst)
        );
    }
}
