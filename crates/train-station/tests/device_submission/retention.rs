//! Pending scratch remains charged until its issuing backend can release it.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use train_station::memory::{AllocationRequest, DeviceFrame, MemoryPolicy, RetentionMode};
use train_station::runtime::{
    CpuExecutionOptions, CpuThreading, EventId, MemoryKind, StreamId, Submission,
    SubmissionResources,
};
use train_station::{BuiltinCpuProvider, DeviceInstance, ErrorKind, Runtime};

use super::support::{FOREIGN, Fake, Finished, State};

#[derive(Debug)]
struct ReleaseOnDrop<'a>(&'a State);

impl Drop for ReleaseOnDrop<'_> {
    fn drop(&mut self) {
        self.0.retired.open();
    }
}

fn runtime(
    (state, other_state): (&Arc<State>, &Arc<State>),
    policy: MemoryPolicy,
) -> (Runtime, DeviceInstance, DeviceInstance) {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .memory_policy(policy)
        .install(BuiltinCpuProvider)
        .unwrap();

    let device = builder
        .register_device_backend(FOREIGN, Fake(Arc::clone(state)))
        .unwrap();

    let other_device = builder
        .register_device_backend(
            (FOREIGN).with_context("other"),
            Fake(Arc::clone(other_state)),
        )
        .unwrap();

    (builder.build().unwrap(), device, other_device)
}

#[test]
fn nonblocking_trim_preserves_pending_backing() {
    // Cover both geometric classes and the exact-size bowl above 64 MiB.
    for bytes in [64, 64 * 1024 * 1024 + 64] {
        let state = Arc::new(State::default());
        let other_state = Arc::new(State::default());
        let policy = MemoryPolicy::bounded(bytes, bytes)
            .unwrap()
            .with_retention(RetentionMode::Fixed);
        let (runtime, device, other_device) = runtime((&state, &other_state), policy);
        let _release = ReleaseOnDrop(&state);
        let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
        let other_backend = Arc::clone(runtime.catalog().device_backend(other_device).unwrap());
        let request = AllocationRequest::new(bytes, 64, device).with_kind(MemoryKind::Device);
        let frame = DeviceFrame::acquire(runtime.pool(), &backend, &[request]).unwrap();
        let stream = StreamId::new(device, 3);
        let address = frame.allocation(0).unwrap().address();

        // SAFETY: no actual accesses; the closed event models pending last access.
        let submission = unsafe {
            Submission::new(
                EventId::new(stream, 9),
                Finished(Arc::clone(&state)),
                SubmissionResources::new(),
            )
        };

        // SAFETY: the event follows every access and does not own the frame.
        unsafe { frame.retire(submission) };

        let pending = runtime.memory_stats();
        assert_eq!(pending.backing_charge(), bytes);
        assert_eq!(pending.cached_charge(), bytes);
        assert_eq!(pending.requested_live_bytes(), 0);
        assert_eq!(runtime.trim_memory(), 0);

        for (kind, device, backend) in [
            (MemoryKind::PinnedHost, device, &backend),
            (MemoryKind::Device, other_device, &other_backend),
            (MemoryKind::Device, device, &other_backend),
        ] {
            let error = DeviceFrame::acquire(
                runtime.pool(),
                backend,
                &[(request).with_kind(kind).with_device(device)],
            )
            .err()
            .unwrap();
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert_eq!(runtime.memory_stats(), pending);
        }

        assert_eq!(
            runtime.set_memory_policy(MemoryPolicy::bounded(0, 0).unwrap()),
            bytes
        );
        assert_eq!(runtime.memory_stats(), pending);
        assert_eq!(runtime.set_memory_policy(policy), 0);

        // SAFETY: the new frame follows the prior accesses on the same stream.
        let frame =
            unsafe { DeviceFrame::acquire_on(runtime.pool(), (&backend, stream), &[request]) }
                .unwrap();
        assert_eq!(frame.allocation(0).unwrap().address(), address);
        drop(frame);
        assert_eq!(runtime.trim_memory(), 0);
        assert_eq!(runtime.memory_stats(), pending);
        assert!(!state.observation.is_open());
        assert_eq!(state.freed.load(Ordering::SeqCst), 0);
        assert_eq!(other_state.allocated.load(Ordering::SeqCst), 0);

        state.retired.open();
        assert_eq!(runtime.trim_memory(), bytes);
        assert_eq!(runtime.trim_memory(), 0);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(runtime.memory_stats().cached_charge(), 0);
        assert_eq!(state.freed.load(Ordering::SeqCst), 1);
        assert_eq!(state.allocated.load(Ordering::SeqCst), 1);
        assert_eq!(other_state.freed.load(Ordering::SeqCst), 0);
        assert_eq!(runtime.memory_diagnostics().header_destroys, 1);
    }
}

#[test]
fn nonblocking_trim_releases_terminal_neighbors_once() {
    for fail in [false, true] {
        let state = Arc::new(State::default());
        let terminal = Arc::new(State::default());
        terminal.retired.open();
        terminal.fail.store(fail, Ordering::Release);
        let (runtime, device) = super::runtime(&state);
        let _release = ReleaseOnDrop(&state);
        let backend = Arc::clone(runtime.catalog().device_backend(device).unwrap());
        let request = AllocationRequest::new(64, 64, device).with_kind(MemoryKind::Device);
        let pending_frame = DeviceFrame::acquire(runtime.pool(), &backend, &[request]).unwrap();
        let terminal_frame = DeviceFrame::acquire(runtime.pool(), &backend, &[request]).unwrap();

        for (frame, completion, index) in
            [(pending_frame, &state, 9), (terminal_frame, &terminal, 10)]
        {
            // SAFETY: synthetic events have no accesses; each models one frame's
            // final reader and owns no frame or allocation.
            unsafe {
                frame.retire(Submission::new(
                    EventId::new(StreamId::new(device, 3), index),
                    Finished(Arc::clone(completion)),
                    SubmissionResources::new(),
                ));
            }
        }

        assert_eq!(runtime.trim_memory(), 64);
        assert_eq!(runtime.trim_memory(), 0);
        assert_eq!(runtime.memory_stats().backing_charge(), 64);
        assert_eq!(runtime.memory_stats().cached_charge(), 64);
        assert_eq!(runtime.memory_diagnostics().header_destroys, 1);
        assert_eq!(state.freed.load(Ordering::SeqCst), 1);
        assert!(!state.observation.is_open());
        assert!(terminal.observation.is_open());

        state.retired.open();
        assert_eq!(runtime.trim_memory(), 64);
        assert_eq!(runtime.trim_memory(), 0);
        assert_eq!(runtime.memory_stats().backing_charge(), 0);
        assert_eq!(runtime.memory_stats().cached_charge(), 0);
        assert_eq!(runtime.memory_diagnostics().header_destroys, 2);
        assert_eq!(state.allocated.load(Ordering::SeqCst), 2);
        assert_eq!(state.freed.load(Ordering::SeqCst), 2);
    }
}
