//! Shared helpers for runtime integration tests.

/// Hard deadline for one child process.
const CHILD_LIMIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Runs one exact test of this executable in a fresh process under a hard deadline and returns
/// its captured output with whether the deadline killed it.
///
/// The deadline is enforced in-process (poll, then kill), so no `timeout` program is needed and
/// the helper behaves the same on Linux and Windows. `cpus` pins the child with `taskset` on
/// Linux; other targets have no pinning, so the pinned case is not applicable there: it returns
/// `None` and prints why.
#[allow(clippy::print_stderr)] // names the pinned case that is not applicable on this target
pub(crate) fn run_exact_child(
    exact: &str,
    env: (&str, &str),
    cpus: Option<&str>,
) -> Option<(std::process::Output, bool)> {
    use std::io::Read;
    use std::process::{Command, Stdio};

    if cpus.is_some() && !cfg!(target_os = "linux") {
        eprintln!("skipped {exact}: CPU affinity pinning is Linux-only; no applicable child here");
        return None;
    }

    let exe = std::env::current_exe().expect("exe");
    let mut command = match cpus {
        Some(cpus) => {
            let mut command = Command::new("taskset");
            command.args(["-c", cpus]).arg(&exe);
            command
        }
        None => Command::new(&exe),
    };

    let mut child = command
        .arg(exact)
        .args(["--exact", "--nocapture", "--test-threads", "1"])
        .env(env.0, env.1)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("child");

    let drain = |mut pipe: Box<dyn Read + Send>| {
        std::thread::spawn(move || {
            let mut bytes = Vec::new();
            let _ = pipe.read_to_end(&mut bytes);
            bytes
        })
    };

    let stdout = drain(Box::new(child.stdout.take().expect("stdout")));
    let stderr = drain(Box::new(child.stderr.take().expect("stderr")));
    let deadline = std::time::Instant::now() + CHILD_LIMIT;

    let (status, timed_out) = loop {
        if let Some(status) = child.try_wait().expect("poll child") {
            break (status, false);
        }
        if std::time::Instant::now() >= deadline {
            child.kill().expect("kill child");
            break (child.wait().expect("reap child"), true);
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    };

    let output = std::process::Output {
        status,
        stdout: stdout.join().expect("stdout reader"),
        stderr: stderr.join().expect("stderr reader"),
    };

    Some((output, timed_out))
}

/// Runs `exact` in a fresh process (see [`run_exact_child`]) and requires it to finish within
/// the deadline with exactly one passing test. Returns `true` so a parent test can `return` when
/// it delegated, including when a pinned case is not applicable on this target.
pub(crate) fn assert_exact_child_passes(
    exact: &str,
    env: (&str, &str),
    cpus: Option<&str>,
) -> bool {
    let Some((output, timed_out)) = run_exact_child(exact, env, cpus) else {
        return true;
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !timed_out && output.status.success() && stdout.contains("1 passed"),
        "timed out after {}s: {timed_out}\nstdout:\n{stdout}\nstderr:\n{}",
        CHILD_LIMIT.as_secs(),
        String::from_utf8_lossy(&output.stderr)
    );

    true
}

/// The child-process protocol of one test: `env` is the variable and value that mark the child.
/// Returns `false` when this process already is that child, so the test body runs; otherwise runs
/// `exact` in a fresh process with `env` set (see [`assert_exact_child_passes`]) and returns `true`
/// so the parent test can `return`.
pub(crate) fn run_in_child(env: (&str, &str), exact: &str) -> bool {
    if std::env::var(env.0).as_deref() == Ok(env.1) {
        return false;
    }
    assert_exact_child_passes(exact, env, None)
}

/// [`run_in_child`] with the `flag=1` marker most tests use.
pub(crate) fn isolate_quiet_process(flag: &str, exact: &str) -> bool {
    run_in_child((flag, "1"), exact)
}

pub(in crate::runtime) fn builtin_runtime() -> crate::runtime::Runtime {
    crate::runtime::Runtime::builder()
        .install(crate::runtime::BuiltinCpuProvider)
        .expect("builtin")
        .build()
        .expect("runtime")
}
