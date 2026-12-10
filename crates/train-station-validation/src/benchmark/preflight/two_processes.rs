//! Independent processes join a controller start gate after their role handshake.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

use super::census::digest;
use super::execute::Execution;
use super::frozen::LIMITS;
use super::{invalid, io_error};
use crate::ValidationError;
use crate::worker::experiment_controls::Control;
use crate::worker::{CaseRequest, MessageKind, decode_frame_with};

const ENGINES: [&str; 3] = ["candidate", "libtorch", "pytorch-python-eager"];

#[derive(Debug)]
enum Event {
    Ready(usize, &'static str, u32),
    Failed(String),
}

#[derive(Debug)]
pub(super) struct Gate {
    index: usize,
    ready: Sender<Event>,
    start: Receiver<()>,
    cpu_set: Option<String>,
}

impl Gate {
    pub(super) fn ready(&self, engine: &'static str, pid: u32) -> Result<(), ValidationError> {
        if let Some(expected) = &self.cpu_set
            && process_cpu_set(pid)? != *expected
        {
            return Err(invalid(
                "process cohort child has a different allowed CPU set",
            ));
        }

        self.ready
            .send(Event::Ready(self.index, engine, pid))
            .map_err(|_| invalid("process cohort controller stopped before ready"))?;
        self.start
            .recv_timeout(Duration::from_secs(90))
            .map_err(|_| invalid("process cohort start was canceled or timed out"))
    }
}

pub(in crate::benchmark) fn count(request: &CaseRequest) -> Option<usize> {
    let suffix = if let Some(suffix) = request.case_id().strip_prefix("workload-two-processes-p") {
        suffix
    } else {
        let force = request.force_path()?;
        let definition = match Control::parse(Some(force)).ok()?? {
            Control::Spin(_) => "trial-spin-",
            Control::Placement(_) => "trial-placement-",
            _ => return None,
        };
        let arm = request.case_id().strip_prefix(definition)?;
        arm.strip_prefix("trial-")
            .or_else(|| arm.strip_prefix("control-"))?
            .strip_prefix(force.name())?
            .strip_prefix("-workload-two-processes-p")?
    };

    if suffix.starts_with("1-") {
        Some(1)
    } else if suffix.starts_with("2-") {
        Some(2)
    } else {
        None
    }
}

pub(super) fn run(
    execution: &Execution,
    request: &CaseRequest,
    count: usize,
) -> Result<String, ValidationError> {
    let cpu_set = cohort_cpu_set(request)?;
    let identity = digest(&request.encode(LIMITS)?);
    let directory = execution.directory(&identity);
    std::fs::create_dir_all(&directory).map_err(io_error)?;
    std::fs::write(directory.join("descriptor.bin"), request.encode(LIMITS)?).map_err(io_error)?;

    let events = std::thread::scope(|scope| {
        let (ready, arrivals) = channel();
        let mut starts = Vec::new();
        let mut handles = Vec::new();
        for index in 0..count {
            let execution = execution.for_process(&identity, index);
            let (start, receiver) = channel();
            starts.push(start);
            let gate = Gate {
                index,
                ready: ready.clone(),
                start: receiver,
                cpu_set: cpu_set.clone(),
            };

            handles.push(scope.spawn(move || {
                let result = execution.run_single(request, Some(&gate));
                if let Err(error) = &result {
                    let _ = gate.ready.send(Event::Failed(error.to_string()));
                }
                result
            }));
        }

        drop(ready);
        let events = release_cohorts(&arrivals, &starts);
        drop(starts);

        let mut completed = Vec::new();
        for handle in handles {
            completed.push(
                handle
                    .join()
                    .map_err(|_| invalid("process cohort controller panicked"))?,
            );
        }

        for result in completed {
            result?;
        }

        events
    })?;

    let mut receipt = header(&identity, count, cpu_set.as_deref());
    for (index, engine, pid) in events {
        let child = directory.join(format!("process{index}")).join(&identity);
        receipt.push_str(&format!(
            "{engine}\t{index}\t{pid}\t{}\n",
            crate::worker::file_sha256(&child.join("exits.tsv"))?
        ));
    }

    std::fs::write(directory.join("two-processes.tsv"), receipt).map_err(io_error)?;
    Ok(identity)
}

fn header(identity: &str, count: usize, cpu_set: Option<&str>) -> String {
    match cpu_set {
        Some(cpu_set) => format!(
            "two-processes-v2\nrequest={identity}\nprocesses={count}\ncpu_set={cpu_set}\nengine\tindex\tpid\texits_sha256\n"
        ),
        None => format!(
            "two-processes-v1\nrequest={identity}\nprocesses={count}\nengine\tindex\tpid\texits_sha256\n"
        ),
    }
}

fn cohort_cpu_set(request: &CaseRequest) -> Result<Option<String>, ValidationError> {
    if matches!(
        Control::parse(request.force_path())?,
        Some(Control::Spin(_) | Control::Placement(_))
    ) {
        process_cpu_set(std::process::id()).map(Some)
    } else {
        Ok(None)
    }
}

fn process_cpu_set(pid: u32) -> Result<String, ValidationError> {
    if !cfg!(target_os = "linux") {
        return Err(invalid(
            "experiment cohort CPU-set proof requires native process-mask inspection",
        ));
    }

    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).map_err(io_error)?;
    status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
        .map(str::trim)
        .filter(|set| {
            !set.is_empty()
                && set
                    .chars()
                    .all(|character| character.is_ascii_digit() || matches!(character, ',' | '-'))
        })
        .map(str::to_string)
        .ok_or_else(|| invalid("process allowed CPU list is missing or malformed"))
}

fn release_cohorts(
    arrivals: &Receiver<Event>,
    starts: &[Sender<()>],
) -> Result<Vec<(usize, &'static str, u32)>, ValidationError> {
    let mut events = Vec::new();

    for engine in ENGINES {
        let mut indices = BTreeSet::new();
        let mut pids = BTreeSet::new();
        let mut cohort = Vec::new();

        for _ in starts {
            let event = arrivals
                .recv_timeout(Duration::from_secs(90))
                .map_err(|_| invalid("process cohort omitted a ready child"))?;
            match event {
                Event::Ready(index, observed, pid)
                    if observed == engine
                        && index < starts.len()
                        && pid != 0
                        && indices.insert(index)
                        && pids.insert(pid) =>
                {
                    cohort.push((index, engine, pid));
                }
                Event::Failed(message) => return Err(ValidationError::process(message)),
                _ => {
                    return Err(invalid(
                        "process cohort engine, child identity or readiness differs",
                    ));
                }
            }
        }

        // Every child is alive and handshaken before either receives its start permit.
        cohort.sort_by_key(|event| event.0);
        events.extend(cohort);

        for start in starts {
            start
                .send(())
                .map_err(|_| invalid("ready process lost its start receiver"))?;
        }
    }

    Ok(events)
}

pub(super) fn replay(
    directory: &Path,
    roles: (&Path, &Path, &Path),
) -> Result<(), ValidationError> {
    let bytes = crate::report::bundle::read_bounded(
        &directory.join("descriptor.bin"),
        LIMITS.max_frame() as u64,
    )?;
    let (kind, payload) = decode_frame_with(&bytes, LIMITS)?;

    if kind != MessageKind::Request {
        return Err(invalid("process cohort descriptor kind differs"));
    }

    let original = CaseRequest::decode(payload, LIMITS)?;
    let count = count(&original).ok_or_else(|| invalid("process cohort has no frozen owner"))?;
    let identity = digest(&bytes);
    let receipt = crate::report::bundle::read_bounded(&directory.join("two-processes.tsv"), 4096)?;
    let text = std::str::from_utf8(&receipt)
        .map_err(|_| invalid("process cohort receipt is not UTF-8"))?;

    let mut lines = text.lines();
    let cpu_set = cohort_cpu_set(&original)?;
    let expected_header = header(&identity, count, cpu_set.as_deref());

    for expected in expected_header.lines() {
        if lines.next() != Some(expected) {
            return Err(invalid("process cohort lifecycle header differs"));
        }
    }

    for index in 0..count {
        let child = directory.join(format!("process{index}")).join(&identity);
        let child_bytes = crate::report::bundle::read_bounded(
            &child.join("descriptor.bin"),
            LIMITS.max_frame() as u64,
        )?;

        if child_bytes != bytes {
            return Err(invalid("process cohort child descriptor differs"));
        }
        super::replay::run(&child, roles)?;
    }

    for engine in ENGINES {
        let mut pids = BTreeSet::new();
        for index in 0..count {
            let child = directory.join(format!("process{index}")).join(&identity);
            let exit_bytes = crate::report::bundle::read_bounded(&child.join("exits.tsv"), 4096)?;
            let exits = std::str::from_utf8(&exit_bytes)
                .map_err(|_| invalid("process cohort exits are not UTF-8"))?;
            let fields = exits
                .lines()
                .skip(1)
                .find(|line| line.starts_with(&format!("{engine}\t")))
                .ok_or_else(|| invalid("process cohort child exit is missing"))?
                .split('\t')
                .collect::<Vec<_>>();
            let pid = fields
                .get(1)
                .ok_or_else(|| invalid("process cohort exit PID is missing"))?;

            if !pids.insert(pid.to_string()) {
                return Err(invalid("process cohort reused one child"));
            }

            let expected = format!(
                "{engine}\t{index}\t{}\t{}",
                pid,
                crate::worker::file_sha256(&child.join("exits.tsv"))?
            );

            if lines.next() != Some(expected.as_str()) {
                return Err(invalid(
                    "process cohort ready/completed/exit identities differ",
                ));
            }
        }
    }

    if lines.next().is_some() {
        return Err(invalid("trailing process cohort receipt"));
    }

    Ok(())
}

#[cfg(test)]
mod tests;
