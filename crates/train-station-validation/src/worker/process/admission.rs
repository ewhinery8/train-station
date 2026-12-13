//! Strict admission receipts on the existing isolated transport.

use super::IsolatedWorker;
use crate::ValidationError;
use crate::worker::{MessageKind, WorkerOutcome};

impl IsolatedWorker {
    pub(crate) fn admit(
        &mut self,
        admission: &crate::worker::admission::Admission,
        expected_engine: &str,
    ) -> Result<Vec<u8>, ValidationError> {
        self.write_all(&admission.encode()?)?;
        let (kind, payload) = self.wait_frame()?;

        if kind == MessageKind::Error {
            let (_, outcome) = WorkerOutcome::decode(&payload, self.config.protocol_limits())?;
            return Err(ValidationError::setup(format!(
                "admission rejected: {outcome:?}"
            )));
        }

        if kind != MessageKind::Admission {
            return Err(ValidationError::process(
                "admission returned a numerical sample",
            ));
        }

        let ticket = admission.request.timing().expect("admission lifecycle");
        let workers = if admission.permission == 1 {
            1
        } else {
            crate::worker::granted_workers(ticket.workers())
        };

        crate::worker::admission::verify_receipt(&payload, (expected_engine, admission, workers))?;

        crate::worker::encode_frame_with(
            MessageKind::Admission,
            &payload,
            self.config.protocol_limits(),
        )
    }
}
