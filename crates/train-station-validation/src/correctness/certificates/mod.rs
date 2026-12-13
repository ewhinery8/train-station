//! Exact mathematical certificates for narrowly identified native VJP errors.

mod authority;
mod classify;
mod evidence;
mod followup;
mod projection;
mod proof;
mod table;
#[cfg(test)]
mod tests;

pub(crate) use authority::CertificateAuthority;
pub(crate) use evidence::{read_artifact, verify_report_exception};
pub use proof::NativeErrorAcceptance;
pub(crate) use proof::{CertificateCase, CertifiedNativeError};
