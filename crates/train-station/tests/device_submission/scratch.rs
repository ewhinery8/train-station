//! Repeated scratch reuse bounds event and resource owners independently of launches.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::memory::{AllocationRequest, DeviceFrame};
use train_station::runtime::{
    Completion, Device, EventId, MemoryKind, StreamId, Submission, SubmissionResources,
};
use train_station::{ErrorKind, Runtime, TensorError};

use super::support::{Gate, State};

#[derive(Default)]
struct Counts {
    created: AtomicUsize,
    events_dropped: AtomicUsize,
    resources_dropped: AtomicUsize,
    waits: AtomicUsize,
    pending_waits: AtomicUsize,
}

impl Counts {
    fn assert_live(&self, expected: usize) {
        let created = self.created.load(Ordering::SeqCst);
        assert_eq!(
            created - self.events_dropped.load(Ordering::SeqCst),
            expected
        );
        assert_eq!(
            created - self.resources_dropped.load(Ordering::SeqCst),
            expected
        );
    }

    fn assert_released(&self) {
        self.assert_live(0);
        assert_eq!(
            self.waits.load(Ordering::SeqCst),
            self.created.load(Ordering::SeqCst)
        );
    }
}

#[derive(Default)]
struct Control {
    retired: Gate,
    observed: Gate,
    fail: bool,
}

struct OpenOnDrop(Arc<Control>);

impl Drop for OpenOnDrop {
    fn drop(&mut self) {
        self.0.retired.open();
    }
}

struct Event {
    counts: Arc<Counts>,
    control: Arc<Control>,
}

// SAFETY: synthetic events start no accesses. The gate independently models each
// submission's last reader; success and failure both wait for that gate.
unsafe impl Completion for Event {
    fn wait(&self) -> Result<(), TensorError> {
        self.counts.waits.fetch_add(1, Ordering::SeqCst);
        if !self.control.retired.is_open() {
            self.counts.pending_waits.fetch_add(1, Ordering::SeqCst);
        }
        self.control.observed.open();
        self.control.retired.wait();
        if self.control.fail {
            Err(TensorError::new(
                ErrorKind::Execution,
                "scratch predecessor failed",
            ))
        } else {
            Ok(())
        }
    }

    fn is_complete(&self) -> bool {
        self.control.retired.is_open()
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        assert!(self.control.retired.is_open());
        self.counts.events_dropped.fetch_add(1, Ordering::SeqCst);
    }
}

struct Resource {
    counts: Arc<Counts>,
    control: Arc<Control>,
}

impl Drop for Resource {
    fn drop(&mut self) {
        assert!(self.control.retired.is_open());
        self.counts.resources_dropped.fetch_add(1, Ordering::SeqCst);
    }
}

fn submission(counts: &Arc<Counts>, event: EventId, control: &Arc<Control>) -> Submission {
    counts.created.fetch_add(1, Ordering::SeqCst);
    let mut resources = SubmissionResources::new();
    resources.retain(Resource {
        counts: Arc::clone(counts),
        control: Arc::clone(control),
    });

    // SAFETY: no accesses or ownership backlinks; resources are independent of
    // the frame and remain owned until this event's own gate opens.
    unsafe {
        Submission::new(
            event,
            Event {
                counts: Arc::clone(counts),
                control: Arc::clone(control),
            },
            resources,
        )
    }
}

fn repeated_reuse(
    (runtime, backend): (&Runtime, &Arc<dyn Device>),
    request: AllocationRequest,
    immediate: bool,
) -> (Arc<Counts>, *mut u8) {
    let stream = StreamId::new(request.device(), 3);
    let counts = Arc::new(Counts::default());
    let mut pending = Vec::new();
    let mut address = std::ptr::null_mut();

    for index in 0..4096 {
        // SAFETY: every synthetic access is ordered on stream 3.
        let frame =
            unsafe { DeviceFrame::acquire_on(runtime.pool(), (backend, stream), &[request]) }
                .unwrap();

        if index == 0 {
            address = frame.allocation(0).unwrap().address();
        }

        assert_eq!(frame.allocation(0).unwrap().address(), address);
        counts.assert_live(pending.len());

        let control = Arc::new(Control::default());
        if immediate {
            control.retired.open();
        } else {
            pending.push(OpenOnDrop(Arc::clone(&control)));
        }

        // SAFETY: the event follows this frame's uses and owns no frame.
        unsafe { frame.retire(submission(&counts, EventId::new(stream, index), &control)) };
        counts.assert_live(if immediate { 1 } else { pending.len() });

        if pending.len() == 32 {
            pending.clear();
        }
    }

    assert_eq!(counts.pending_waits.load(Ordering::SeqCst), 0);

    (counts, address)
}

#[test]
fn same_stream_scratch_reuse_and_cross_stream_event_wait() {
    for immediate in [true, false] {
        let state = Arc::new(State::default());
        let (runtime, device) = super::runtime(&state);
        let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
        let stream = StreamId::new(device, 3);
        let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
        let (counts, address) = repeated_reuse((&runtime, &backend), request, immediate);
        assert_eq!(state.allocated.load(Ordering::SeqCst), 1);

        // A terminal newer event must not hide any of these older readers.
        let first = Arc::new(Control::default());
        let mut pending = Vec::new();

        for index in 4096..4104 {
            // SAFETY: accesses remain ordered on stream 3.
            let frame =
                unsafe { DeviceFrame::acquire_on(runtime.pool(), (&backend, stream), &[request]) }
                    .unwrap();

            let control = if index == 4096 {
                Arc::clone(&first)
            } else {
                Arc::new(Control::default())
            };

            if index == 4103 {
                control.retired.open();
            }
            pending.push(OpenOnDrop(Arc::clone(&control)));

            // SAFETY: each event follows all uses of its frame, with no backlink.
            unsafe { frame.retire(submission(&counts, EventId::new(stream, index), &control)) };
        }

        counts.assert_live(8);
        assert_eq!(runtime.trim_memory(), 0);

        let release = std::thread::spawn(move || {
            first.observed.wait();
            drop(pending);
        });

        let other_stream = StreamId::new(device, 4);
        // SAFETY: stream 4 receives the address only after all prior readers end.
        let other = unsafe {
            DeviceFrame::acquire_on(runtime.pool(), (&backend, other_stream), &[request])
        }
        .unwrap();

        release.join().unwrap();
        assert_eq!(other.allocation(0).unwrap().address(), address);
        counts.assert_released();

        let done = Arc::new(Control::default());
        done.retired.open();
        // SAFETY: terminal event follows stream 4's synthetic use.
        unsafe { other.retire(submission(&counts, EventId::new(other_stream, 1), &done)) };
        assert_eq!(runtime.trim_memory(), 64);

        for kind in [MemoryKind::PinnedHost, MemoryKind::Managed] {
            let frame =
                DeviceFrame::acquire(runtime.pool(), &backend, &[(request).with_kind(kind)])
                    .unwrap();
            assert_eq!(frame.allocation(0).unwrap().kind(), kind);
        }

        drop(runtime);
        counts.assert_released();
        assert_eq!(state.allocated.load(Ordering::SeqCst), 3);
        assert_eq!(state.freed.load(Ordering::SeqCst), 3);
    }
}

#[test]
fn scratch_history_applies_backpressure_at_64_records() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
    let stream = StreamId::new(device, 3);
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    let counts = Arc::new(Counts::default());
    let mut controls = Vec::<OpenOnDrop>::new();

    for index in 0..1024 {
        // Once full, release only the oldest after its wait starts. All newer
        // records remain pending, so every subsequent reuse exercises the cap.
        let release = if index >= 64 {
            let oldest: Arc<Control> = Arc::clone(&controls[index - 64].0);
            Some(std::thread::spawn(move || {
                oldest.observed.wait();
                oldest.retired.open();
            }))
        } else {
            None
        };

        // SAFETY: synthetic uses are ordered on stream 3.
        let frame =
            unsafe { DeviceFrame::acquire_on(runtime.pool(), (&backend, stream), &[request]) }
                .unwrap();

        if let Some(release) = release {
            release.join().unwrap();
        }
        counts.assert_live(index.min(63));

        let control = Arc::new(Control::default());
        controls.push(OpenOnDrop(Arc::clone(&control)));

        // SAFETY: the event follows all uses and owns no frame or allocation.
        unsafe {
            frame.retire(submission(
                &counts,
                EventId::new(stream, index as u64),
                &control,
            ))
        };
        counts.assert_live((index + 1).min(64));
    }

    assert_eq!(counts.pending_waits.load(Ordering::SeqCst), 1024 - 64);
    assert_eq!(state.allocated.load(Ordering::SeqCst), 1);

    for control in &controls {
        control.0.retired.open();
    }

    assert_eq!(runtime.trim_memory(), 64);
    counts.assert_released();
    assert_eq!(state.freed.load(Ordering::SeqCst), 1);
}

#[test]
fn scratch_history_backpressure_preserves_failure() {
    let state = Arc::new(State::default());
    let (runtime, device) = super::runtime(&state);
    let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
    let stream = StreamId::new(device, 3);
    let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
    let counts = Arc::new(Counts::default());
    let mut controls = Vec::new();

    for index in 0..64 {
        // SAFETY: synthetic uses are ordered on stream 3.
        let frame =
            unsafe { DeviceFrame::acquire_on(runtime.pool(), (&backend, stream), &[request]) }
                .unwrap();
        let control = Arc::new(Control {
            fail: index == 0,
            ..Control::default()
        });
        controls.push(OpenOnDrop(Arc::clone(&control)));
        // SAFETY: the event follows all frame accesses and has no backlink.
        unsafe { frame.retire(submission(&counts, EventId::new(stream, index), &control)) };
    }

    counts.assert_live(64);
    let first = Arc::clone(&controls[0].0);
    let observed = Arc::clone(&counts);

    let release = std::thread::spawn(move || {
        first.observed.wait();
        observed.assert_live(64);
        drop(controls);
    });

    // SAFETY: a failure in the oldest record must prevent address publication.
    let error = unsafe { DeviceFrame::acquire_on(runtime.pool(), (&backend, stream), &[request]) }
        .err()
        .unwrap();

    release.join().unwrap();
    assert_eq!(error.kind(), ErrorKind::Execution);
    assert_eq!(error.message(), "scratch predecessor failed");
    counts.assert_released();
    assert_eq!(runtime.memory_stats().backing_charge(), 0);
    assert_eq!(state.freed.load(Ordering::SeqCst), 1);
}

#[test]
fn scratch_predecessor_failure_survives_newer_success_and_owner_drop() {
    for final_drop in [false, true] {
        for cross_stream in [false, true] {
            let state = Arc::new(State::default());
            let (runtime, device) = super::runtime(&state);
            let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
            let stream = StreamId::new(device, 3);
            let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
            let counts = Arc::new(Counts::default());
            let failed = Arc::new(Control {
                fail: true,
                ..Control::default()
            });
            let success = Arc::new(Control::default());
            let _release_on_unwind = [
                OpenOnDrop(Arc::clone(&failed)),
                OpenOnDrop(Arc::clone(&success)),
            ];
            let mut witness = None;

            for (index, control) in [&failed, &success].into_iter().enumerate() {
                // SAFETY: all synthetic uses follow previous work on stream 3.
                let frame = unsafe {
                    DeviceFrame::acquire_on(runtime.pool(), (&backend, stream), &[request])
                }
                .unwrap();
                let submission = submission(&counts, EventId::new(stream, index as u64), control);

                if index == 0 {
                    witness = Some(submission.clone());
                }

                // SAFETY: event follows all frame accesses and has no backlink.
                unsafe { frame.retire(submission) };
            }

            success.retired.open();
            assert_eq!(runtime.trim_memory(), 0);
            counts.assert_live(2);

            if final_drop {
                let control = Arc::clone(&failed);
                let observed = Arc::clone(&counts);

                let release = std::thread::spawn(move || {
                    control.observed.wait();
                    observed.assert_live(2);
                    control.retired.open();
                });

                drop(runtime);
                release.join().unwrap();
            } else {
                failed.retired.open();

                let next = if cross_stream {
                    StreamId::new(device, 4)
                } else {
                    stream
                };

                // SAFETY: failure must be reported before an address is published.
                let error = unsafe {
                    DeviceFrame::acquire_on(runtime.pool(), (&backend, next), &[request])
                }
                .err()
                .unwrap();

                assert_eq!(error.kind(), ErrorKind::Execution);
                assert_eq!(error.message(), "scratch predecessor failed");
                assert_eq!(runtime.memory_stats().backing_charge(), 0);
            }

            // An external observer still sees the predecessor's exact cached verdict.
            let witness = witness.unwrap();

            for _ in 0..2 {
                assert_eq!(
                    witness.wait().unwrap_err().message(),
                    "scratch predecessor failed"
                );
            }

            assert_eq!(counts.resources_dropped.load(Ordering::SeqCst), 2);
            assert_eq!(counts.events_dropped.load(Ordering::SeqCst), 1);
            drop(witness);
            counts.assert_released();
            assert_eq!(state.freed.load(Ordering::SeqCst), 1);
        }
    }
}
