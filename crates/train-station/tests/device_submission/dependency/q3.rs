//! Joined terminal-error and independent-request recovery acceptance.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::{ErrorKind, Tensor};

use super::{Control, chain, input, runtime};

#[test]
fn predecessor_failure_never_reads_or_publishes_downstream_storage() {
    let control = Control::new();
    control.jobs[0].failed.store(true, Ordering::Release);
    let (runtime, device, state) = runtime(&control, true);
    let first = chain(&input(&runtime, &device), 0);
    let output = chain(&first, 1);
    let release = Arc::clone(&control);
    let observer = std::thread::spawn(move || {
        release.jobs[1].submitted.wait();
        release.jobs[0].ready.wait();
        assert!(!release.jobs[0].done.is_open());
        release.jobs[0].release.open();
    });

    for tensor in [&output, &first, &output] {
        let error = tensor.eval().err().unwrap();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert_eq!(error.message(), "controlled dependency failure");
    }
    observer.join().unwrap();
    assert!(!control.jobs[1].ready.is_open());
    assert!(control.jobs[0].done.is_open() && control.jobs[1].done.is_open());

    // A terminal predecessor belongs to its request, including while its failed
    // output remains alive. It must not poison an independent submission.
    let recovered = chain(&input(&runtime, &device), 2);
    let bits: Vec<_> = recovered
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(
        bits,
        [
            1.0f32.to_bits(),
            (-0.0f32).to_bits(),
            1,
            f32::INFINITY.to_bits()
        ]
    );
    assert!(control.jobs[2].done.is_open());
    assert_eq!(control.calls.load(Ordering::SeqCst), 3);

    drop((first, output, recovered, runtime));
    assert_eq!(control.alive_code.load(Ordering::SeqCst), 0);
    assert_eq!(
        state.allocated.load(Ordering::SeqCst),
        state.freed.load(Ordering::SeqCst)
    );
}

#[test]
fn empty_transfer_observes_failed_predecessor_without_touching_addresses() {
    let control = Control::new();
    control.jobs[0].failed.store(true, Ordering::Release);
    let (runtime, device, _) = runtime(&control, true);
    let source = runtime.enter(|| {
        Tensor::from_iter(std::iter::empty::<f32>(), &[0])
            .unwrap()
            .to_device(&device)
            .unwrap()
    });
    let first = chain(&source, 0);
    let release = Arc::clone(&control);
    let observer = std::thread::spawn(move || {
        release.jobs[0].observed.wait();
        release.jobs[0].release.open();
    });

    assert_eq!(
        first
            .to_device(runtime.cpu_device().unwrap())
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Execution
    );

    observer.join().unwrap();
}
