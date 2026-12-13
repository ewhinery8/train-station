//! Deep ownership graphs must not recurse through the owner's thread stack.
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::TensorError;
use train_station::runtime::{Completion, EventId, StreamId, Submission, SubmissionResources};

struct Done;
// SAFETY: these synthetic events have no outstanding accesses.
unsafe impl Completion for Done {
    fn wait(&self) -> Result<(), TensorError> {
        Ok(())
    }

    fn is_complete(&self) -> bool {
        true
    }
}

struct Count(Arc<AtomicUsize>);
impl Drop for Count {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn long_submission_resource_chain_drops_on_a_bounded_stack() {
    let owner = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let stream = StreamId::new(*owner.cpu_device().unwrap(), 0);
    let count = Arc::new(AtomicUsize::new(0));
    let mut chain = None;

    for index in 0..100_000 {
        let mut resources = SubmissionResources::new();
        if let Some(previous) = chain {
            resources.retain(previous);
        }
        resources.retain(Count(Arc::clone(&count)));
        // SAFETY: no actual work; resources own the acyclic predecessor chain.
        chain = Some(unsafe { Submission::new(EventId::new(stream, index), Done, resources) });
    }

    std::thread::Builder::new()
        .stack_size(64 * 1024)
        .spawn(move || drop(chain))
        .unwrap()
        .join()
        .unwrap();

    assert_eq!(count.load(Ordering::Relaxed), 100_000);
}

#[test]
fn concurrent_wait_releases_owned_resources_once_before_last_handle_drop() {
    struct Once(Arc<AtomicUsize>);
    impl Drop for Once {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let owner = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let drops = Arc::new(AtomicUsize::new(0));
    let mut resources = SubmissionResources::new();
    resources.retain(Once(Arc::clone(&drops)));
    // SAFETY: no accesses; terminal completion permits release on any waiting thread.
    let submission = unsafe {
        Submission::new(
            EventId::new(StreamId::new(*owner.cpu_device().unwrap(), 0), 0),
            Done,
            resources,
        )
    };

    let threads: Vec<_> = (0..8)
        .map(|_| {
            let submission = submission.clone();
            std::thread::spawn(move || {
                submission.wait().unwrap();
                assert!(submission.is_complete());
            })
        })
        .collect();

    for thread in threads {
        thread.join().unwrap();
    }

    assert_eq!(drops.load(Ordering::SeqCst), 1);
    drop(submission);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}
