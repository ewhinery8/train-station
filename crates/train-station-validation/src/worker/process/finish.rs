//! Successful natural worker exit, distinct from kill-and-reap cleanup.

use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use super::IsolatedWorker;
use crate::ValidationError;

/// Natural successful exit after stdin closure and complete stdout/stderr draining.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ProcessExit {
    pid: u32,
    code: i32,
    stderr: Vec<u8>,
    stderr_truncated: bool,
}

impl ProcessExit {
    #[inline]
    pub const fn pid(&self) -> u32 {
        self.pid
    }

    #[inline]
    pub const fn code(&self) -> i32 {
        self.code
    }

    #[inline]
    pub fn stderr(&self) -> &[u8] {
        &self.stderr
    }

    #[inline]
    pub const fn stderr_truncated(&self) -> bool {
        self.stderr_truncated
    }
}

impl IsolatedWorker {
    /// Closes stdin and requires a successful exit without unconsumed protocol output.
    /// Failure still kills and reaps the child; cleanup cannot create an exit receipt.
    pub fn finish(mut self) -> Result<ProcessExit, ValidationError> {
        let pid = self.id();
        self.stdin.take();
        let started = Instant::now();
        let timeout = Duration::from_millis(self.config.timeout_milliseconds());

        let status = loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if started.elapsed() < timeout => thread::sleep(Duration::from_millis(1)),
                Ok(None) => return Err(ValidationError::process("worker natural exit timed out")),
                Err(error) => return Err(ValidationError::process(error.to_string())),
            }
        };

        while !self.drains_finished() {
            self.reject_trailing_output()?;
            if started.elapsed() >= timeout {
                return Err(ValidationError::process(
                    "worker pipes did not close after natural exit",
                ));
            }
            thread::sleep(Duration::from_millis(1));
        }

        self.reject_trailing_output()?;
        self.drain_alive.store(false, Ordering::Release);
        self.join_stdout()?;
        let (stderr, stderr_truncated) = self.take_stderr()?;

        if !status.success() {
            return Err(ValidationError::process(format!(
                "worker natural exit failed: {status}; stderr={}",
                String::from_utf8_lossy(&stderr)
            )));
        }
        Ok(ProcessExit {
            pid,
            code: status.code().expect("successful exit has a code"),
            stderr,
            stderr_truncated,
        })
    }

    fn reject_trailing_output(&self) -> Result<(), ValidationError> {
        match self.stdout.take() {
            None => Ok(()),
            Some(Ok(_)) => Err(ValidationError::process(
                "worker emitted an unconsumed frame before exit",
            )),
            Some(Err(error)) => Err(ValidationError::process(format!(
                "worker emitted malformed trailing output: {}",
                error.message()
            ))),
        }
    }

    #[inline]
    fn drains_finished(&self) -> bool {
        self.stdout_thread
            .as_ref()
            .is_none_or(thread::JoinHandle::is_finished)
            && self
                .stderr
                .as_ref()
                .is_none_or(thread::JoinHandle::is_finished)
    }

    pub(super) fn wait_for_drains(&mut self, started: Instant) -> Result<(), ValidationError> {
        let timeout = Duration::from_millis(self.config.timeout_milliseconds());

        while !self.drains_finished() {
            if started.elapsed() >= timeout {
                // A descendant can retain a pipe after the direct child is reaped.
                // Its readers own their buffers; detaching them keeps cleanup bounded.
                self.stdout_thread.take();
                self.stderr.take();
                return Err(ValidationError::process("worker pipe draining timed out"));
            }
            thread::sleep(Duration::from_millis(1));
        }

        Ok(())
    }

    pub(super) fn join_stdout(&mut self) -> Result<(), ValidationError> {
        if let Some(handle) = self.stdout_thread.take() {
            handle
                .join()
                .map_err(|_| ValidationError::process("stdout drain panicked"))?;
        }
        Ok(())
    }
}
