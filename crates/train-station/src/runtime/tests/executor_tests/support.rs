use crate::runtime::{AdmissionPriority, AdmissionRequest, ClientId};

pub(in crate::runtime) fn production(client: ClientId, requested: usize) -> AdmissionRequest {
    AdmissionRequest::new(client, requested, AdmissionPriority::Production)
}

pub(in crate::runtime) fn isolate(probe: &str, exact: &str, cpus: Option<&str>) {
    crate::runtime::tests::support::assert_exact_child_passes(
        exact,
        ("TS_EXECUTOR_CHILD", probe),
        cpus,
    );
}

pub(in crate::runtime) fn isolated(probe: &str) -> bool {
    std::env::var("TS_EXECUTOR_CHILD").as_deref() == Ok(probe)
}

pub(in crate::runtime) fn deadline<T: Send + 'static>(
    millis: u64,
    body: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (send, recv) = std::sync::mpsc::channel();
    std::thread::spawn(move || send.send(body()).expect("send"));
    recv.recv_timeout(std::time::Duration::from_millis(millis))
        .expect("deadline")
}
