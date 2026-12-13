use std::io::{self, Read};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::super::{IsolatedWorker, Mailbox, StdoutDrain, spawn_stderr, spawn_stdout};
use crate::ValidationErrorKind;
use crate::worker::{
    BackendKind, Handshake, ProtocolLimits, WorkerConfiguration, WorkerRole, WorkerSettings,
};

fn worker(script: &str) -> IsolatedWorker {
    let mut command = Command::new("/bin/sh");
    command.args(["-c", script]);
    let configuration = WorkerConfiguration::new(
        WorkerRole::Candidate,
        BackendKind::Cpu,
        WorkerSettings::DEFAULT.with_timeout_milliseconds(500),
    )
    .unwrap();
    IsolatedWorker::from_command(command, configuration).unwrap()
}

#[test]
fn natural_finish_waits_for_stdin_eof_and_collects_stderr() {
    let process = worker("while read -r line; do :; done; printf drained >&2");
    let pid = process.id();
    let receipt = process.finish().unwrap();

    assert_eq!(receipt.pid(), pid);
    assert_eq!(receipt.code(), 0);
    assert_eq!(receipt.stderr(), b"drained");
    assert!(!receipt.stderr_truncated());
}

#[test]
fn natural_finish_rejects_failed_exit_and_trailing_protocol_output() {
    let frame = Handshake::new(WorkerRole::Candidate, ProtocolLimits::DEFAULT.max_frame())
        .encode()
        .unwrap();
    let escaped: String = frame.iter().map(|byte| format!("\\{byte:03o}")).collect();

    for script in [
        "exit 7".to_string(),
        "printf '\\001'".to_string(),
        format!("printf '{escaped}{escaped}'"),
    ] {
        let error = worker(&script).finish().unwrap_err();
        assert_eq!(error.kind(), ValidationErrorKind::Process);
        assert!(
            error.message().contains("natural exit failed")
                || error.message().contains("trailing output")
                || error.message().contains("unconsumed frame"),
            "{error}"
        );
    }
}

#[test]
fn natural_finish_times_out_instead_of_issuing_a_success_receipt() {
    let error = worker("while read -r line; do :; done; exec sleep 30")
        .finish()
        .unwrap_err();
    assert_eq!(error.kind(), ValidationErrorKind::Process);
    assert!(error.message().contains("natural exit timed out"));
}

#[test]
fn shutdown_cancels_a_full_stdout_mailbox() {
    let frame = Handshake::new(WorkerRole::Candidate, ProtocolLimits::DEFAULT.max_frame())
        .encode()
        .unwrap();
    let bytes = frame.repeat(2);

    let mailbox = Arc::new(Mailbox::new());
    let alive = Arc::new(AtomicBool::new(true));
    let handle = spawn_stdout(
        std::io::Cursor::new(bytes),
        StdoutDrain {
            mailbox: Arc::clone(&mailbox),
            limits: ProtocolLimits::DEFAULT,
            alive: Arc::clone(&alive),
        },
    );

    let started = Instant::now();
    while mailbox.state.load(Ordering::Acquire) != super::super::FULL {
        assert!(started.elapsed() < Duration::from_secs(5));
        thread::yield_now();
    }

    alive.store(false, Ordering::Release);
    while !handle.is_finished() {
        assert!(started.elapsed() < Duration::from_secs(5));
        thread::yield_now();
    }

    handle.join().unwrap();
    assert!(mailbox.take().unwrap().is_ok());
    assert!(mailbox.take().is_none());
}

#[test]
fn stderr_drain_preserves_truncation_and_read_failures() {
    let (bytes, truncated) =
        spawn_stderr(io::Cursor::new(vec![b'x'; super::super::STDERR_CAP + 1]))
            .join()
            .unwrap()
            .unwrap();
    assert_eq!(bytes.len(), super::super::STDERR_CAP);
    assert!(truncated);

    struct FailedRead;

    impl Read for FailedRead {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("controlled stderr read failure"))
        }
    }

    let error = spawn_stderr(FailedRead).join().unwrap().unwrap_err();
    assert!(error.message().contains("controlled stderr read failure"));
}
