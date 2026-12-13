//! Isolated child process: bounded pipes, timeout kill/reap, V1 frames.

use std::cell::UnsafeCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::{
    CaseRequest, Handshake, MessageKind, ProtocolLimits, WorkerConfiguration, WorkerOutcome,
    WorkerRole, read_frame_with,
};
use crate::ValidationError;
use crate::contract::operation_error;

const STDERR_CAP: usize = 64 * 1024;
const EMPTY: u8 = 0;
const FULL: u8 = 1;

mod admission;
mod finish;
#[cfg(test)]
mod tests;

/// One spawned worker with independently drained stdout and stderr.
pub struct IsolatedWorker {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: Arc<Mailbox>,
    stderr: Option<JoinHandle<StderrResult>>,
    config: WorkerConfiguration,
    drain_alive: Arc<AtomicBool>,
    stdout_thread: Option<JoinHandle<()>>,
}

impl IsolatedWorker {
    pub fn spawn(executable: &Path, config: WorkerConfiguration) -> Result<Self, ValidationError> {
        Self::from_command(Command::new(executable), config)
    }

    pub fn from_command(
        mut command: Command,
        config: WorkerConfiguration,
    ) -> Result<Self, ValidationError> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                ValidationError::process(format!(
                    "{}: {error}",
                    command.get_program().to_string_lossy()
                ))
            })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| ValidationError::process("worker stdin missing"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| ValidationError::process("worker stdout missing"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| ValidationError::process("worker stderr missing"))?;

        let mailbox = Arc::new(Mailbox::new());
        let drain_alive = Arc::new(AtomicBool::new(true));
        let stdout_thread = Some(spawn_stdout(
            stdout,
            StdoutDrain {
                mailbox: Arc::clone(&mailbox),
                limits: config.protocol_limits(),
                alive: Arc::clone(&drain_alive),
            },
        ));
        let stderr = Some(spawn_stderr(stderr));

        Ok(Self {
            child,
            stdin: Some(stdin),
            stdout: mailbox,
            stderr,
            config,
            drain_alive,
            stdout_thread,
        })
    }

    #[inline]
    pub const fn configuration(&self) -> WorkerConfiguration {
        self.config
    }

    #[inline]
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn handshake(&mut self, expected: WorkerRole) -> Result<Handshake, ValidationError> {
        let offer = Handshake::new(expected, self.config.protocol_limits().max_frame());
        self.write_all(&offer.encode()?)?;
        let (kind, payload) = self.wait_frame()?;

        if kind != MessageKind::Handshake {
            return Err(ValidationError::process("worker handshake kind"));
        }

        let reply = Handshake::decode(&payload)?;
        if reply.role() != expected {
            return Err(ValidationError::process("worker handshake role"));
        }

        Ok(reply)
    }

    pub fn execute(&mut self, request: &CaseRequest) -> Result<WorkerOutcome, ValidationError> {
        self.write_all(&request.encode(self.config.protocol_limits())?)?;
        let (kind, payload) = self.wait_frame()?;

        if kind != MessageKind::Reply && kind != MessageKind::Error {
            return Err(ValidationError::process("worker reply kind"));
        }

        let (case_id, outcome) = WorkerOutcome::decode(&payload, self.config.protocol_limits())?;
        if case_id != request.case_id() {
            return Err(ValidationError::process("worker reply case identity"));
        }

        Ok(outcome)
    }

    pub fn loader_maps(&self) -> Result<String, ValidationError> {
        #[cfg(unix)]
        {
            let path = format!("/proc/{}/maps", self.child.id());
            std::fs::read_to_string(&path)
                .map_err(|error| ValidationError::process(error.to_string()))
        }

        #[cfg(not(unix))]
        {
            Err(ValidationError::process(
                "candidate loader maps unavailable on this OS",
            ))
        }
    }

    pub fn shutdown(&mut self) -> Result<(Vec<u8>, bool), ValidationError> {
        self.drain_alive.store(false, Ordering::Release);
        self.stdin.take();
        let _ = self.child.kill();
        let _ = self.child.wait();
        self.wait_for_drains(Instant::now())?;
        self.join_stdout()?;
        self.take_stderr()
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), ValidationError> {
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| ValidationError::process("worker stdin closed"))?;
        stdin
            .write_all(bytes)
            .map_err(|error| ValidationError::process(error.to_string()))?;
        stdin
            .flush()
            .map_err(|error| ValidationError::process(error.to_string()))
    }

    fn wait_frame(&mut self) -> Result<(MessageKind, Vec<u8>), ValidationError> {
        let deadline = Instant::now() + Duration::from_millis(self.config.timeout_milliseconds());

        loop {
            if let Some(frame) = self.stdout.take() {
                return map_pipe(frame);
            }

            if Instant::now() >= deadline {
                let _ = self.shutdown();
                return Err(ValidationError::process("worker timed out"));
            }

            match self.child.try_wait() {
                Ok(Some(status)) => {
                    if let Some(frame) = self.stdout.take() {
                        return map_pipe(frame);
                    }
                    thread::sleep(Duration::from_millis(5));
                    if let Some(frame) = self.stdout.take() {
                        return map_pipe(frame);
                    }
                    let (stderr, _) = self.take_stderr().unwrap_or_default();
                    return Err(ValidationError::process(exited(status, &stderr)));
                }
                Ok(None) => thread::sleep(Duration::from_millis(1)),
                Err(error) => return Err(ValidationError::process(error.to_string())),
            }
        }
    }

    fn take_stderr(&mut self) -> Result<(Vec<u8>, bool), ValidationError> {
        match self.stderr.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| ValidationError::process("stderr drain panicked"))?,
            None => Ok((Vec::new(), false)),
        }
    }
}

/// A worker's unexpected exit, with the end of what it wrote to stderr.
fn exited(status: std::process::ExitStatus, stderr: &[u8]) -> String {
    const TAIL_BYTES: usize = 2048;

    let text = String::from_utf8_lossy(&stderr[stderr.len().saturating_sub(TAIL_BYTES)..]);
    let text = text.trim();
    if text.is_empty() {
        format!("worker exited: {status}")
    } else {
        format!("worker exited: {status}; stderr: {text}")
    }
}

impl Drop for IsolatedWorker {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

type FrameResult = Result<(MessageKind, Vec<u8>), ValidationError>;
type StderrResult = Result<(Vec<u8>, bool), ValidationError>;

struct Mailbox {
    slot: UnsafeCell<Option<FrameResult>>,
    state: AtomicU8,
}

// SAFETY: one drain thread publishes, the parent consumes, sequenced by `state`.
unsafe impl Sync for Mailbox {}
// SAFETY: the mailbox is moved into the drain thread and the parent IsolatedWorker.
unsafe impl Send for Mailbox {}

impl Mailbox {
    const fn new() -> Self {
        Self {
            slot: UnsafeCell::new(None),
            state: AtomicU8::new(EMPTY),
        }
    }

    fn publish(&self, frame: FrameResult, alive: &AtomicBool) -> bool {
        while self.state.load(Ordering::Acquire) == FULL {
            if !alive.load(Ordering::Acquire) {
                return false;
            }
            thread::sleep(Duration::from_millis(1));
        }

        // SAFETY: state is EMPTY, so no reader holds the slot.
        unsafe {
            *self.slot.get() = Some(frame);
        }
        self.state.store(FULL, Ordering::Release);
        true
    }

    fn take(&self) -> Option<FrameResult> {
        if self.state.load(Ordering::Acquire) != FULL {
            return None;
        }

        // SAFETY: state is FULL, this thread is the unique consumer.
        let value = unsafe { (*self.slot.get()).take() };
        self.state.store(EMPTY, Ordering::Release);
        value
    }
}

struct StdoutDrain {
    mailbox: Arc<Mailbox>,
    limits: ProtocolLimits,
    alive: Arc<AtomicBool>,
}

fn spawn_stdout(stdout: impl Read + Send + 'static, drain: StdoutDrain) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut stdout = BufReader::new(stdout);

        while drain.alive.load(Ordering::Acquire) {
            // EOF between frames is a normal close; a partial frame is a protocol failure.
            match stdout.fill_buf() {
                Ok([]) => break,
                Ok(_) => {}
                Err(error) => {
                    drain.mailbox.publish(
                        Err(ValidationError::process(error.to_string())),
                        &drain.alive,
                    );
                    break;
                }
            }

            match read_frame_with(&mut stdout, drain.limits) {
                Ok((kind, payload)) => {
                    if !drain.mailbox.publish(Ok((kind, payload)), &drain.alive) {
                        break;
                    }
                }
                Err(error) => {
                    drain.mailbox.publish(Err(error), &drain.alive);
                    break;
                }
            }
        }
    })
}

fn spawn_stderr(mut stderr: impl Read + Send + 'static) -> JoinHandle<StderrResult> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let mut truncated = false;

        loop {
            match stderr.read(&mut chunk) {
                Ok(0) => break,
                Ok(count) => append_bounded(&mut buf, &chunk[..count], &mut truncated),
                Err(error) => return Err(ValidationError::process(error.to_string())),
            }
        }

        Ok((buf, truncated))
    })
}

fn append_bounded(buf: &mut Vec<u8>, chunk: &[u8], truncated: &mut bool) {
    let room = STDERR_CAP.saturating_sub(buf.len());

    if chunk.len() > room {
        buf.extend_from_slice(&chunk[..room]);
        *truncated = true;
    } else {
        buf.extend_from_slice(chunk);
    }
}

fn map_pipe(
    frame: Result<(MessageKind, Vec<u8>), ValidationError>,
) -> Result<(MessageKind, Vec<u8>), ValidationError> {
    frame.map_err(|error| ValidationError::process(error.message()))
}

pub(crate) fn encode_outputs(
    tensors: &[train_station::Tensor],
) -> Result<WorkerOutcome, ValidationError> {
    let mut encoded = Vec::with_capacity(tensors.len());

    for tensor in tensors {
        let bytes = encode_tensor_bytes(tensor)?;
        let shape = tensor
            .shape()
            .iter()
            .map(|dim| u64::try_from(*dim).unwrap_or(u64::MAX))
            .collect();
        encoded.push(super::wire::EncodedTensor::new(shape, bytes));
    }

    Ok(WorkerOutcome::Outputs(encoded))
}

pub(crate) fn encode_tensor_bytes(
    tensor: &train_station::Tensor,
) -> Result<Vec<u8>, ValidationError> {
    // Validation observation is an explicit transfer; product kernels never
    // reconstruct host tensors. The active owner supplies the exact CPU context.
    let host;
    let tensor = if tensor.device().identity() == train_station::runtime::CPU_DEVICE {
        tensor
    } else {
        let runtime = train_station::default_runtime().map_err(operation_error)?;
        let cpu = runtime
            .cpu_device()
            .ok_or_else(|| ValidationError::process("CUDA observation requires registered CPU"))?;
        host = tensor.to_device(cpu).map_err(operation_error)?;
        &host
    };

    if tensor.dtype().caps().boolean {
        let values = tensor
            .to_vec::<train_station::Bool>()
            .map_err(operation_error)?;
        return Ok(values.into_iter().map(|value| value.0).collect());
    }

    match tensor.dtype().name() {
        "i8" => encode_le(tensor, i8::to_le_bytes),
        "u8" => encode_le(tensor, u8::to_le_bytes),
        "i16" => encode_le(tensor, i16::to_le_bytes),
        "u16" => encode_le(tensor, u16::to_le_bytes),
        "i32" => encode_le(tensor, i32::to_le_bytes),
        "u32" => encode_le(tensor, u32::to_le_bytes),
        "i64" => encode_le(tensor, i64::to_le_bytes),
        "u64" => encode_le(tensor, u64::to_le_bytes),
        "i128" => encode_le(tensor, i128::to_le_bytes),
        "u128" => encode_le(tensor, u128::to_le_bytes),
        "f16" => encode_le(tensor, |value: train_station::F16| value.0.to_le_bytes()),
        "bf16" => encode_le(tensor, |value: train_station::Bf16| value.0.to_le_bytes()),
        "c64" => encode_le(tensor, |value: train_station::C64| {
            let mut bytes = [0; 8];
            bytes[..4].copy_from_slice(&value.re.to_le_bytes());
            bytes[4..].copy_from_slice(&value.im.to_le_bytes());
            bytes
        }),
        "c128" => encode_le(tensor, |value: train_station::C128| {
            let mut bytes = [0; 16];
            bytes[..8].copy_from_slice(&value.re.to_le_bytes());
            bytes[8..].copy_from_slice(&value.im.to_le_bytes());
            bytes
        }),
        "f64" => encode_le(tensor, f64::to_le_bytes),
        _ => encode_le(tensor, f32::to_le_bytes),
    }
}

/// Logical-order little-endian element bytes of a tensor of `T`.
fn encode_le<T: train_station::Element, const WIDTH: usize>(
    tensor: &train_station::Tensor,
    encode: fn(T) -> [u8; WIDTH],
) -> Result<Vec<u8>, ValidationError> {
    let values = tensor.to_vec::<T>().map_err(operation_error)?;
    let mut bytes = Vec::with_capacity(values.len() * WIDTH);

    for value in values {
        bytes.extend_from_slice(&encode(value));
    }

    Ok(bytes)
}
