//! Native reference C ABI lifetime wrappers over the descriptor mirrors in `abi`.

use std::ptr;

use crate::{ValidationError, ValidationErrorKind};

mod abi;
mod run;

pub(super) use abi::{
    ABI_VERSION, CaseDescriptor, ConfigurationDescriptor, DTYPE_BF16, DTYPE_BOOL, DTYPE_C64,
    DTYPE_C128, DTYPE_F16, DTYPE_F32, DTYPE_F64, DTYPE_I8, DTYPE_I16, DTYPE_I32, DTYPE_I64,
    DTYPE_I128, DTYPE_U8, DTYPE_U16, DTYPE_U32, DTYPE_U64, DTYPE_U128, ErrorBuffer, KIND_UNSET,
    PART_METADATA, PART_VALUES, RUN_BACKWARD_PREPARE, RUN_BACKWARD_TIMED, RUN_DIV_TRUNC_COMPLETED,
    RUN_FORWARD, RUN_FORWARD_BACKWARD_TIMED, RUN_FORWARD_TIMED, RUN_MIXED_FLOOR_COMPLETED,
    RUN_PREPARE_TRACKED, RUN_RETAINED_PREPARE, RUN_RETAINED_TIMED, RUN_VJP, STATUS_EXCEPTION,
    STATUS_INVALID, STATUS_OK, STATUS_UNSUPPORTED, TensorDescriptor,
};
#[cfg(test)]
pub(super) use abi::{
    PART_TIMED_OBSERVATION, RUN_DIV_TRUNC_ACCUMULATE, RUN_DIV_TRUNC_OBSERVATION,
    RUN_MIXED_FLOOR_OBSERVATION, RUN_TIMED_OBSERVATION,
};
pub(super) use run::RunDescriptor;

enum ReferenceContext {}
enum ReferenceCase {}
enum ReferenceResult {}

unsafe extern "C" {
    /// # Safety
    /// Attributes point to the readable slice for the duration of this nonexecuting call.
    fn reference_admit_recipe(
        recipe_id: u32,
        attributes: *const u8,
        attributes_bytes: u64,
        cuda: u32,
    ) -> i32;
    /// # Safety
    /// Live `configuration` and `output`; unique handle on success.
    fn reference_create(
        configuration: *const ConfigurationDescriptor,
        output: *mut *mut ReferenceContext,
        error: *mut ErrorBuffer,
    ) -> i32;
    /// # Safety
    /// Live create handle and descriptors; nested pointers valid for the call.
    fn reference_prepare(
        context: *mut ReferenceContext,
        descriptor: *const CaseDescriptor,
        output: *mut *mut ReferenceCase,
        error: *mut ErrorBuffer,
    ) -> i32;
    /// # Safety
    /// Live prepare handle plus `descriptor` and `output`.
    fn reference_run(
        prepared_case: *mut ReferenceCase,
        descriptor: *const RunDescriptor,
        output: *mut *mut ReferenceResult,
        error: *mut ErrorBuffer,
    ) -> i32;
    /// # Safety
    /// Live run handle; `destination` writable for `capacity` when non-null.
    #[allow(clippy::too_many_arguments)]
    fn reference_export(
        result: *const ReferenceResult,
        ordinal: u32,
        part: u32,
        destination: *mut u8,
        capacity: u64,
        required: *mut u64,
        error: *mut ErrorBuffer,
    ) -> i32;
    /// # Safety
    /// Unique `reference_run` handle, or null.
    fn reference_destroy_result(result: *mut ReferenceResult);
    /// # Safety
    /// Unique `reference_prepare` handle, or null.
    fn reference_destroy_case(prepared_case: *mut ReferenceCase);
    /// # Safety
    /// Unique `reference_create` handle, or null.
    fn reference_destroy_context(context: *mut ReferenceContext);
}

struct ErrorScratch {
    storage: [u8; 4096],
    buffer: ErrorBuffer,
}

impl ErrorScratch {
    fn new() -> Self {
        Self {
            storage: [0; 4096],
            buffer: ErrorBuffer {
                bytes: ptr::null_mut(),
                capacity: 0,
                written: 0,
                required: 0,
                kind: KIND_UNSET,
            },
        }
    }

    fn as_mut_ptr(&mut self) -> *mut ErrorBuffer {
        self.buffer.bytes = self.storage.as_mut_ptr();
        self.buffer.capacity = self.storage.len() as u64;
        self.buffer.written = 0;
        self.buffer.required = 0;
        self.buffer.kind = KIND_UNSET;
        &raw mut self.buffer
    }

    fn message(&self) -> String {
        let n = self.buffer.written.min(self.buffer.capacity) as usize;
        String::from_utf8_lossy(&self.storage[..n]).into_owned()
    }
}

fn check_status(status: i32, error: &ErrorScratch) -> Result<(), ValidationError> {
    if status == STATUS_OK {
        return Ok(());
    }

    let message = if error.message().is_empty() {
        format!("native status {status}")
    } else {
        error.message()
    };

    if status == STATUS_EXCEPTION {
        return match native_error_kind(error.buffer.kind) {
            Some(operation) => Err(ValidationError::operation(operation, message)),
            None => Err(ValidationError::new(
                ValidationErrorKind::Process,
                format!("unclassified native exception: {message}"),
            )),
        };
    }

    let kind = match status {
        STATUS_UNSUPPORTED | STATUS_INVALID => ValidationErrorKind::Setup,
        _ => ValidationErrorKind::Process,
    };

    Err(ValidationError::new(kind, message))
}

/// Shim kind tags match `worker/wire` operation kinds. Unset and unknown tags are not a kind.
fn native_error_kind(code: u32) -> Option<train_station::ErrorKind> {
    Some(match code {
        0 => train_station::ErrorKind::Shape,
        1 => train_station::ErrorKind::Dtype,
        2 => train_station::ErrorKind::Device,
        3 => train_station::ErrorKind::Layout,
        4 => train_station::ErrorKind::Allocation,
        5 => train_station::ErrorKind::Execution,
        6 => train_station::ErrorKind::Gradient,
        7 => train_station::ErrorKind::Catalog,
        8 => train_station::ErrorKind::Index,
        _ => return None,
    })
}

/// Native context handle. Destroyed by `reference_destroy_context`.
pub(super) struct NativeContext {
    ptr: *mut ReferenceContext,
}

impl NativeContext {
    pub(super) fn create(config: &ConfigurationDescriptor) -> Result<Self, ValidationError> {
        let mut out = ptr::null_mut();
        let mut error = ErrorScratch::new();

        // SAFETY: `config` and `error` are live; `out` is a valid write destination.
        let status = unsafe { reference_create(config, &raw mut out, error.as_mut_ptr()) };
        check_status(status, &error)?;

        if out.is_null() {
            return Err(ValidationError::process("native context is null"));
        }
        Ok(Self { ptr: out })
    }

    pub(super) fn prepare(
        &self,
        descriptor: &CaseDescriptor,
    ) -> Result<NativeCase, ValidationError> {
        let mut out = ptr::null_mut();
        let mut error = ErrorScratch::new();

        // SAFETY: `self.ptr` came from `reference_create` and is not destroyed.
        let status =
            unsafe { reference_prepare(self.ptr, descriptor, &raw mut out, error.as_mut_ptr()) };
        check_status(status, &error)?;

        if out.is_null() {
            return Err(ValidationError::process("native case is null"));
        }
        Ok(NativeCase { ptr: out })
    }
}

impl Drop for NativeContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr` is a unique context from `reference_create`.
            unsafe { reference_destroy_context(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Native prepared case. Destroyed by `reference_destroy_case`.
pub(super) struct NativeCase {
    ptr: *mut ReferenceCase,
}

impl NativeCase {
    pub(super) fn run(&self, descriptor: &RunDescriptor) -> Result<NativeResult, ValidationError> {
        let mut out = ptr::null_mut();
        let mut error = ErrorScratch::new();

        // SAFETY: `self.ptr` came from `reference_prepare` and is not destroyed.
        let status =
            unsafe { reference_run(self.ptr, descriptor, &raw mut out, error.as_mut_ptr()) };
        check_status(status, &error)?;

        if out.is_null() {
            return Err(ValidationError::process("native result is null"));
        }
        Ok(NativeResult { ptr: out })
    }
}

impl Drop for NativeCase {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr` is a unique case from `reference_prepare`.
            unsafe { reference_destroy_case(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Native result. Destroyed by `reference_destroy_result`.
pub(super) struct NativeResult {
    ptr: *mut ReferenceResult,
}

impl NativeResult {
    pub(super) fn export(&self, query: ExportQuery) -> Result<Vec<u8>, ValidationError> {
        let mut required = 0u64;
        let mut error = ErrorScratch::new();

        // SAFETY: null destination with zero capacity is the size-negotiation call.
        let status = unsafe {
            reference_export(
                self.ptr,
                query.ordinal,
                query.part,
                ptr::null_mut(),
                0,
                &raw mut required,
                error.as_mut_ptr(),
            )
        };
        check_status(status, &error)?;

        let mut bytes = vec![0u8; required as usize];
        let mut error = ErrorScratch::new();

        // SAFETY: `bytes` is writable for `required` bytes; `self.ptr` is live.
        let status = unsafe {
            reference_export(
                self.ptr,
                query.ordinal,
                query.part,
                bytes.as_mut_ptr(),
                required,
                &raw mut required,
                error.as_mut_ptr(),
            )
        };
        check_status(status, &error)?;

        Ok(bytes)
    }
}

impl Drop for NativeResult {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr` is a unique result from `reference_run`.
            unsafe { reference_destroy_result(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Export ordinal and part tag.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct ExportQuery {
    pub(super) ordinal: u32,
    pub(super) part: u32,
}

/// Ask the loaded native shim to resolve its actual dispatch callable without tensor imports.
pub(crate) fn admit_recipe(
    recipe: super::RecipeId,
    attributes: &[u8],
    cuda: bool,
) -> Result<(), ValidationError> {
    // SAFETY: the borrowed attribute slice remains live and readable through this call.
    let status = unsafe {
        reference_admit_recipe(
            recipe.as_u32(),
            attributes.as_ptr(),
            attributes.len() as u64,
            u32::from(cuda),
        )
    };

    if status != STATUS_OK {
        return Err(ValidationError::setup(format!(
            "native compiled recipe admission rejected recipe {} status {status}",
            recipe.as_u32()
        )));
    }

    Ok(())
}

#[cfg(test)]
mod tests;
