//! A generated PTX module owned by the context it was loaded into.
use std::ffi::{CString, c_int, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cuda::context::Context;
use crate::cuda::ffi::{self, check};
use crate::cuda::fused::probe::{FunctionAttributes, FusedProbe};
use crate::cuda::fused::ptx::{self, FusedSpec};
use crate::{DeviceInstance, TensorError};

/// Bytes of driver JIT log kept for a failed load.
const LOG_BYTES: usize = 4096;

/// Source of module identities; zero is never issued (it marks an empty graph slot).
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// Loaded code and its function handles for every emitted vector width.
///
/// Every submission retains an `Arc` of this module (through the entry, and directly in
/// its flight), so the final unload runs only after the last access event. Graph leases
/// hold the `Arc` too, so no instance of the module is in flight when it drops. The module keeps
/// its context alive until after unloading.
#[derive(Debug)]
pub(crate) struct GeneratedModule {
    context: Arc<Context>,
    id: u64,
    module: usize,
    functions: [usize; 4],
    /// Driver-reported thread limit of each function (registers can lower it below the block).
    max_threads: [u32; 4],
    ptx_len: usize,
    probe: Option<Arc<FusedProbe>>,
}

impl GeneratedModule {
    /// Loads `ptx` (the text of [`ptx::emit`] for `spec`) through the driver JIT,
    /// resolves every entry the spec carries and records its resource use.
    ///
    /// # Errors
    /// A JIT rejection (with the driver's error log), a missing entry or a driver failure.
    /// Nothing stays loaded on error.
    pub(crate) fn load(
        context: &Arc<Context>,
        (spec, ptx): (&FusedSpec, &str),
        probe: Option<&Arc<FusedProbe>>,
    ) -> Result<Arc<Self>, TensorError> {
        let image = CString::new(ptx)
            .map_err(|_| crate::cuda::error("generated PTX contains an interior nul byte"))?;
        let _current = context.enter()?;

        let mut error_log = vec![0u8; LOG_BYTES];
        let mut info_log = vec![0u8; LOG_BYTES];
        let mut names = [
            ffi::JIT_ERROR_LOG_BUFFER,
            ffi::JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
            ffi::JIT_INFO_LOG_BUFFER,
            ffi::JIT_INFO_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut values: [*mut c_void; 4] = [
            error_log.as_mut_ptr().cast(),
            LOG_BYTES as *mut c_void,
            info_log.as_mut_ptr().cast(),
            LOG_BYTES as *mut c_void,
        ];
        let mut module = std::ptr::null_mut();
        // SAFETY: the image is a nul-terminated string and both log buffers are live
        // writable regions of the sizes the options declare; the context is current.
        let status = unsafe {
            ffi::cuModuleLoadDataEx(
                &mut module,
                image.as_ptr().cast(),
                names.len() as u32,
                names.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };

        if status != 0 {
            let log = error_log
                .split(|byte| *byte == 0)
                .next()
                .unwrap_or_default();
            return Err(crate::cuda::error(format!(
                "CUDA load generated module failed ({status}): {}",
                String::from_utf8_lossy(log).trim()
            )));
        }

        // From here the module is owned: any later error unloads it through Drop.
        let mut owned = Self {
            context: Arc::clone(context),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            module: module as usize,
            functions: [0; 4],
            max_threads: [0; 4],
            ptx_len: ptx.len(),
            probe: probe.cloned(),
        };

        if let Some(probe) = probe {
            probe.modules_loaded.fetch_add(1, Ordering::Relaxed);
        }

        for (slot, width) in ptx::WIDTHS.into_iter().enumerate() {
            if !spec.has_width(width) {
                continue;
            }

            let name = CString::new(ptx::entry_name(slot)).expect("entry names have no nul");
            let mut function = std::ptr::null_mut();
            check(
                // SAFETY: live module of the current context; the name is nul-terminated.
                unsafe { ffi::cuModuleGetFunction(&mut function, module, name.as_ptr()) },
                "resolve generated entry",
            )?;
            owned.functions[slot] = function as usize;

            let attribute = |which: c_int| -> Result<u32, TensorError> {
                let mut value = 0;
                check(
                    // SAFETY: live function of the current context and an initialized slot.
                    unsafe { ffi::cuFuncGetAttribute(&mut value, which, function) },
                    "query generated entry",
                )?;
                Ok(u32::try_from(value).unwrap_or(0))
            };
            owned.max_threads[slot] = attribute(ffi::FUNC_MAX_THREADS_PER_BLOCK)?;

            if let Some(probe) = probe {
                probe.record(
                    slot,
                    FunctionAttributes {
                        registers: attribute(ffi::FUNC_NUM_REGS)?,
                        local_bytes: attribute(ffi::FUNC_LOCAL_SIZE_BYTES)?,
                        shared_bytes: attribute(ffi::FUNC_SHARED_SIZE_BYTES)?,
                    },
                );
            }
        }

        Ok(Arc::new(owned))
    }

    /// The function of vector width `width`, if the module carries it.
    #[inline]
    pub(crate) fn function(&self, width: u32) -> Option<usize> {
        let slot = ptx::width_slot(width)?;
        Some(self.functions[slot]).filter(|function| *function != 0)
    }

    /// Whether every function the module carries can launch `block` threads per block.
    pub(crate) fn supports_block(&self, block: u32) -> bool {
        self.functions
            .iter()
            .zip(self.max_threads)
            .all(|(function, limit)| *function == 0 || limit >= block)
    }

    /// Identity of this load, distinct among all modules ever loaded in the process.
    #[inline]
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    #[inline]
    pub(crate) const fn context(&self) -> &Arc<Context> {
        &self.context
    }

    #[inline]
    pub(crate) const fn probe(&self) -> Option<&Arc<FusedProbe>> {
        self.probe.as_ref()
    }

    /// A flight on this module's context stream.
    #[inline]
    pub(crate) fn launch(
        &self,
        device: DeviceInstance,
    ) -> Result<crate::cuda::context::Flight, TensorError> {
        self.context.launch(device)
    }

    #[inline]
    pub(crate) const fn ptx_len(&self) -> usize {
        self.ptx_len
    }
}

impl Drop for GeneratedModule {
    fn drop(&mut self) {
        // Every submission that used this module retired before the last owner dropped.
        // If the context cannot be entered the module is left to context teardown, which
        // unloads everything it created; nothing can launch it any more.
        let Ok(_current) = self.context.enter() else {
            return;
        };

        // Graph instances launch this module's functions: destroy them before the unload.
        self.context
            .graphs
            .retire_module(self.id, self.probe.as_ref());

        // SAFETY: live module of the current context with no outstanding launches.
        let unloaded = unsafe { ffi::cuModuleUnload(self.module as ffi::Handle) } == 0;
        if let (true, Some(probe)) = (unloaded, &self.probe) {
            probe.modules_unloaded.fetch_add(1, Ordering::Relaxed);
        }
    }
}
