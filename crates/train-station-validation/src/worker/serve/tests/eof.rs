use std::io::{self, Read};

use super::super::{StdioSession, serve_requests};
use crate::ValidationError;
use crate::worker::{CandidateRegistry, ProtocolLimits, WorkerRole};

fn serve(input: &mut impl Read) -> Result<(), ValidationError> {
    let registry = CandidateRegistry::new();
    serve_requests(
        StdioSession {
            role: WorkerRole::Candidate,
            registry: &registry,
            limits: ProtocolLimits::DEFAULT,
        },
        input,
        &mut Vec::new(),
    )
}

#[test]
fn request_stream_accepts_only_eof_between_complete_frames() {
    serve(&mut io::Cursor::new([])).unwrap();

    for bytes in [vec![1], vec![2, 0, 0, 0, 1], vec![2, 0, 0, 0, 255, 255]] {
        assert!(serve(&mut io::Cursor::new(bytes)).is_err());
    }
}

#[test]
fn request_stream_propagates_read_failure_instead_of_clean_eof() {
    struct FailedRead;

    impl Read for FailedRead {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("controlled request read failure"))
        }
    }

    let error = serve(&mut FailedRead).unwrap_err();
    assert!(error.message().contains("controlled request read failure"));
}
