use crate::TensorError;
use crate::runtime::submission::{Completion, EventId, StreamId, SubmissionResources};
use crate::runtime::{Runtime, Submission};

fn check_detached_slots(reserved: usize) {
    let runtime = crate::default_runtime().unwrap();

    assert!(runtime.inner.submissions.borrow().is_empty());
    assert_eq!(runtime.inner.submission_launches.get(), reserved);

    let permits: Vec<_> = (reserved..64)
        .map(|_| runtime.admit_submission().unwrap())
        .collect();

    assert!(runtime.admit_submission().is_err());
    assert!(!runtime.reclaim_submissions());
    drop(permits);
}

struct Probe(usize);

// SAFETY: no actual accesses; callbacks only check the owner-local slots.
unsafe impl Completion for Probe {
    fn wait(&self) -> Result<(), TensorError> {
        if self.0 != 0 {
            check_detached_slots(self.0);
        }
        Ok(())
    }

    fn is_complete(&self) -> bool {
        if self.0 == 0 {
            return false;
        }
        check_detached_slots(self.0);
        true
    }
}

impl Drop for Probe {
    fn drop(&mut self) {
        if self.0 != 0 {
            check_detached_slots(self.0);
        }
    }
}

#[test]
fn pressure_sweep_counts_detached_slots_during_callbacks() {
    let runtime = Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        // A pending neighbor must survive both terminal retirements.
        for (index, reserved) in [0, 3, 2].into_iter().enumerate() {
            let mut resources = SubmissionResources::new();
            if reserved != 0 {
                resources.retain(Probe(reserved));
            }

            // SAFETY: synthetic records have no payload accesses or backlinks.
            let submission = unsafe {
                Submission::new(
                    EventId::new(
                        StreamId::new(*runtime.cpu_device().unwrap(), 0),
                        index as u64,
                    ),
                    Probe(reserved),
                    resources,
                )
            };
            runtime.admit_submission().unwrap().publish(submission);
        }

        assert!(runtime.reclaim_submissions());
        assert_eq!(runtime.inner.submission_launches.get(), 0);
        assert_eq!(runtime.inner.submissions.borrow().len(), 1);
        assert!(!runtime.reclaim_submissions());
    });
}

struct ReclaimInWait;

// SAFETY: no payload accesses; the callback only attempts terminal retirement.
unsafe impl Completion for ReclaimInWait {
    fn wait(&self) -> Result<(), TensorError> {
        let runtime = crate::default_runtime().unwrap();
        assert!(!runtime.reclaim_submissions());
        assert_eq!(runtime.inner.submissions.borrow().len(), 1);
        assert_eq!(runtime.inner.submission_launches.get(), 0);
        Ok(())
    }

    fn is_complete(&self) -> bool {
        panic!("pressure must skip the current completion before polling");
    }
}

#[test]
fn pressure_sweep_skips_the_current_completion() {
    let runtime = Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut resources = SubmissionResources::new();
        resources.retain(());

        // SAFETY: the synthetic event has no payload accesses or backlinks.
        let submission = unsafe {
            Submission::new(
                EventId::new(StreamId::new(*runtime.cpu_device().unwrap(), 0), 0),
                ReclaimInWait,
                resources,
            )
        };

        runtime
            .admit_submission()
            .unwrap()
            .publish(submission.clone());
        submission.wait().unwrap();

        // Observed records no longer own resources and need no binding retry.
        assert!(!runtime.reclaim_submissions());
        assert!(runtime.inner.submissions.borrow().is_empty());
        submission.wait().unwrap();
    });
}

struct Complete;

// SAFETY: synthetic terminal event with no outstanding accesses.
unsafe impl Completion for Complete {
    fn wait(&self) -> Result<(), TensorError> {
        Ok(())
    }

    fn is_complete(&self) -> bool {
        true
    }
}

#[test]
fn prelaunch_retry_requires_retirement_and_runs_once() {
    for owns_resources in [false, true] {
        let runtime = Runtime::builder()
            .install(crate::BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        let mut resources = SubmissionResources::new();
        if owns_resources {
            resources.retain(());
        }

        // SAFETY: synthetic terminal event with independently owned resources.
        let submission = unsafe {
            Submission::new(
                EventId::new(StreamId::new(*runtime.cpu_device().unwrap(), 0), 0),
                Complete,
                resources,
            )
        };
        runtime.admit_submission().unwrap().publish(submission);

        let mut attempts = 0;
        let error = runtime
            .retry_storage(|| {
                attempts += 1;
                Err::<(), _>(TensorError::new(crate::ErrorKind::Allocation, "pressure"))
            })
            .unwrap_err();

        assert_eq!(error.message(), "pressure");
        assert_eq!(attempts, if owns_resources { 2 } else { 1 });
        assert!(runtime.inner.submissions.borrow().is_empty());
    }
}
