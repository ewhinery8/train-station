#[test]
fn reservations_bound_reentrant_launches_and_rollback() {
    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    let mut permits = Vec::new();
    for _ in 0..64 {
        permits.push(runtime.admit_submission().unwrap());
    }

    assert!(runtime.admit_submission().is_err());
    drop(permits.pop());
    let replacement = runtime.admit_submission().unwrap();
    assert!(runtime.admit_submission().is_err());
    drop((replacement, permits));

    assert_eq!(runtime.inner.submission_launches.get(), 0);
    drop(runtime.admit_submission().unwrap());
    assert_eq!(runtime.inner.submission_launches.get(), 0);
}

struct Done(bool);
// SAFETY: synthetic terminal completion; the reentry branch starts no access.
unsafe impl super::Completion for Done {
    fn wait(&self) -> Result<(), crate::TensorError> {
        if self.0 {
            let runtime = crate::default_runtime().unwrap();
            let mut reservations = Vec::new();

            for _ in 0..63 {
                reservations.push(runtime.admit_submission().unwrap());
            }
            assert!(
                runtime.admit_submission().is_err(),
                "retiring flight still occupies one slot"
            );

            drop(reservations);
        }
        Ok(())
    }

    fn is_complete(&self) -> bool {
        true
    }
}

#[test]
fn retiring_flight_counts_during_reentrant_completion() {
    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for index in 0..64 {
            let permit = runtime.admit_submission().unwrap();
            // SAFETY: no actual work; first completion probes owner reentry.
            let submission = unsafe {
                super::Submission::new(
                    super::EventId::new(
                        super::StreamId::new(*runtime.cpu_device().unwrap(), 0),
                        index,
                    ),
                    Done(index == 0),
                    super::SubmissionResources::new(),
                )
            };
            permit.publish(submission);
        }

        drop(runtime.admit_submission().unwrap());
        assert_eq!(runtime.inner.submission_launches.get(), 0);
        assert!(runtime.inner.submissions.borrow().is_empty());
    });
}

struct ReenterDrain;
// SAFETY: synthetic terminal completion; reentry performs no payload accesses.
unsafe impl super::Completion for ReenterDrain {
    fn wait(&self) -> Result<(), crate::TensorError> {
        let runtime = crate::default_runtime().unwrap();
        assert!(runtime.admit_submission().is_err());
        assert_eq!(runtime.inner.submissions.borrow().len(), 64);
        assert_eq!(runtime.inner.submission_launches.get(), 0);
        Ok(())
    }

    fn is_complete(&self) -> bool {
        true
    }
}

#[test]
fn admission_restores_record_instead_of_waiting_on_current_completion() {
    let runtime = crate::Runtime::builder()
        .install(crate::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let event = |index| {
            super::EventId::new(
                super::StreamId::new(*runtime.cpu_device().unwrap(), 0),
                index,
            )
        };
        // SAFETY: no accesses; its callback checks reentrant bounded admission.
        let first = unsafe {
            super::Submission::new(event(0), ReenterDrain, super::SubmissionResources::new())
        };
        runtime.admit_submission().unwrap().publish(first.clone());
        for index in 1..64 {
            // SAFETY: no accesses and no callback in these synthetic records.
            let done = unsafe {
                super::Submission::new(event(index), Done(false), super::SubmissionResources::new())
            };
            runtime.admit_submission().unwrap().publish(done);
        }
        first.wait().unwrap();
        drop(runtime.admit_submission().unwrap());
        assert_eq!(runtime.inner.submissions.borrow().len(), 63);
    });
}
