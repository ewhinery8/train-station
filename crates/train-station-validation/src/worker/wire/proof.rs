//! Completed lifecycle evidence. No duration can enter this outcome.

use super::TimingTicket;
use crate::ValidationError;

pub(crate) const RETIRED: u8 = 128;
const FENCED: u8 = 4;
const FAULTS: u8 = 8 | 16;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct CompletedFacts {
    ticket: TimingTicket,
    owner_calls: Vec<u32>,
    output_bytes: u64,
    effective_workers: u32,
    admitted_workers: u32,
    flags: u8,
    slots: Vec<super::PublicationSlot>,
}

impl CompletedFacts {
    pub(crate) fn new(ticket: TimingTicket, owner_calls: Vec<u32>, output_bytes: u64) -> Self {
        Self {
            ticket,
            owner_calls,
            output_bytes,
            effective_workers: 1,
            admitted_workers: 0,
            flags: 0,
            slots: Vec::new(),
        }
    }

    pub(crate) fn with_slots(mut self, slots: Vec<super::PublicationSlot>) -> Self {
        self.slots = slots;
        self
    }

    #[inline]
    pub fn slots(&self) -> &[super::PublicationSlot] {
        &self.slots
    }

    pub(crate) fn verify_publications(
        &self,
        values: &[super::EncodedTensor],
    ) -> Result<(), ValidationError> {
        super::publication::validate(&self.slots, values)
    }

    pub(crate) fn with_observations(mut self, grant: (u32, u32), flags: u8) -> Self {
        (self.effective_workers, self.admitted_workers) = grant;
        self.flags = flags;
        self
    }

    /// Refuses changed lifecycle identity or missing work, completion and final retirement.
    pub fn verify(&self, ticket: TimingTicket) -> Result<(), ValidationError> {
        if ticket.scope() == super::TimingScope::ProcessCold
            || self.ticket != ticket
            || self.owner_calls.len() != ticket.owners().max(1) as usize
            || self
                .owner_calls
                .iter()
                .any(|&calls| calls == 0 || calls != ticket.iterations())
            || self.effective_workers == 0
            || self.admitted_workers > self.effective_workers
            || self.flags & (FENCED | RETIRED) != FENCED | RETIRED
            || self.flags & FAULTS != 0
            || self.flags & !(FENCED | RETIRED | FAULTS | 64) != 0
            || (self.flags & 64 != 0 && ticket.scope() == super::TimingScope::ForwardWarm)
        {
            return Err(ValidationError::process(
                "incomplete or mismatched lifecycle proof",
            ));
        }

        Ok(())
    }

    #[inline]
    pub const fn ticket(&self) -> TimingTicket {
        self.ticket
    }
    #[inline]
    pub fn owner_calls(&self) -> &[u32] {
        &self.owner_calls
    }
    #[inline]
    pub const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }
    #[inline]
    pub const fn effective_workers(&self) -> u32 {
        self.effective_workers
    }
    #[inline]
    pub const fn admitted_workers(&self) -> u32 {
        self.admitted_workers
    }
    #[inline]
    pub const fn flags(&self) -> u8 {
        self.flags
    }
}

#[cfg(test)]
mod tests;
