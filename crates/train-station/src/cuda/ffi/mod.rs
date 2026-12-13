//! CUDA driver 13.x and NVRTC 13.x native ABI. No CUDA symbols enter core.
//!
//! Native builds are restricted to x86-64 Linux GNU. Libraries and all symbols
//! are loaded together at the first provider construction, never at process startup.
#![allow(non_snake_case)] // Vendor ABI spellings.

use std::ffi::{CStr, CString, OsStr, c_char, c_int, c_uint, c_void};
use std::os::unix::ffi::OsStrExt;
use std::sync::OnceLock;

use crate::TensorError;

pub(crate) type Handle = *mut c_void;
pub(crate) type Address = u64;

/// `CUjit_option` values of `cuModuleLoadDataEx` (CUDA 13 `cuda.h`).
pub(crate) const JIT_INFO_LOG_BUFFER: c_int = 3;
pub(crate) const JIT_INFO_LOG_BUFFER_SIZE_BYTES: c_int = 4;
pub(crate) const JIT_ERROR_LOG_BUFFER: c_int = 5;
pub(crate) const JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
/// `CUfunction_attribute` values of `cuFuncGetAttribute`.
pub(crate) const FUNC_MAX_THREADS_PER_BLOCK: c_int = 0;
pub(crate) const FUNC_SHARED_SIZE_BYTES: c_int = 1;
pub(crate) const FUNC_LOCAL_SIZE_BYTES: c_int = 3;
pub(crate) const FUNC_NUM_REGS: c_int = 4;
/// `CUdevice_attribute` values of `cuDeviceGetAttribute`.
pub(crate) const DEVICE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(crate) const DEVICE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const DEVICE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
/// `CUpointer_attribute` values of `cuPointerGetAttribute`.
pub(crate) const POINTER_CONTEXT: c_int = 1;
pub(crate) const POINTER_DEVICE_ORDINAL: c_int = 9;

/// `CUDA_KERNEL_NODE_PARAMS_v2` of CUDA 13 `cuda.h`, the layout the `_v2` graph entry points
/// read: function, grid and block extents, dynamic shared bytes, parameter array pointers,
/// the unused `CUkernel` alternative and the owning context (null selects the current one).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct KernelNodeParams {
    pub(crate) function: Handle,
    pub(crate) grid: [c_uint; 3],
    pub(crate) block: [c_uint; 3],
    pub(crate) shared_bytes: c_uint,
    pub(crate) kernel_params: *mut *mut c_void,
    pub(crate) extra: *mut *mut c_void,
    pub(crate) kernel: Handle,
    pub(crate) context: Handle,
}

// glibc provides the loader; libdl also supports GNU systems predating glibc 2.34.
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> Handle;
    fn dlsym(handle: Handle, symbol: *const c_char) -> Handle;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: Handle) -> c_int;
}

const INSTALL: &str = "install a CUDA 13-capable NVIDIA driver (libcuda.so.1) and NVRTC 13.x \
    (libnvrtc.so.13 with matching builtins); set CUDA_DRIVER_LIB_DIR and CUDA_NVRTC_LIB_DIR \
    for extra runtime search directories";

/// An owned dlopen reference. Successful tables retain both references for process life.
#[derive(Debug)]
struct Library {
    handle: usize,
    path: CString,
}

impl Library {
    fn try_open(name: &CStr, directories: Option<&OsStr>) -> Result<Self, TensorError> {
        let mut diagnostics = match Self::open_path(name.to_owned()) {
            Ok(library) => return Ok(library),
            Err(message) => message,
        };

        if let Some(directories) = directories {
            for directory in std::env::split_paths(directories) {
                if directory.as_os_str().is_empty() {
                    continue;
                }
                let path = directory.join(OsStr::from_bytes(name.to_bytes()));
                let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
                    crate::cuda::error("CUDA runtime library path contains a nul byte")
                })?;

                match Self::open_path(path) {
                    Ok(library) => return Ok(library),
                    Err(message) => {
                        diagnostics.push_str("; ");
                        diagnostics.push_str(&message);
                    }
                }
            }
        }

        Err(crate::cuda::error(format!(
            "CUDA runtime load failed: {diagnostics}; {INSTALL}"
        )))
    }

    fn symbol(&self, name: &CStr) -> Result<Handle, TensorError> {
        // SAFETY: clear this thread's old loader error before resolving a nul-terminated
        // symbol from our still-owned dlopen handle.
        let pointer = unsafe {
            dlerror();
            dlsym(self.handle as Handle, name.as_ptr())
        };
        let message = loader_error();

        if message.is_some() || pointer.is_null() {
            return Err(crate::cuda::error(format!(
                "CUDA runtime symbol {} in {}: {}; {INSTALL}",
                name.to_string_lossy(),
                self.path.to_string_lossy(),
                message
                    .as_deref()
                    .unwrap_or("loader returned a null function address"),
            )));
        }

        Ok(pointer)
    }

    fn open_path(path: CString) -> Result<Self, String> {
        // SAFETY: path is nul-terminated. Linux RTLD_NOW (2), with default RTLD_LOCAL,
        // resolves dependencies immediately without exporting these symbols globally.
        let handle = unsafe { dlopen(path.as_ptr(), 2) };

        if handle.is_null() {
            let message = loader_error().unwrap_or_else(|| "dlopen returned null".to_owned());
            return Err(format!("{}: {message}", path.to_string_lossy()));
        }

        Ok(Self {
            handle: handle as usize,
            path,
        })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: this reference was opened exactly once. Failed tables publish no
        // function pointers; successful tables are static and never reach this Drop.
        let _ = unsafe { dlclose(self.handle as Handle) };
    }
}

fn loader_error() -> Option<String> {
    // SAFETY: dlerror is thread-local; copy its optional nul-terminated message before
    // another loader call can invalidate it.
    let message = unsafe { dlerror() };

    if message.is_null() {
        None
    } else {
        // SAFETY: nonnull dlerror result is valid until the next loader call here.
        Some(
            unsafe { CStr::from_ptr(message) }
                .to_string_lossy()
                .into_owned(),
        )
    }
}

macro_rules! native_api {
    ($($library:ident {
        $($(#[$metadata:meta])* pub(crate) fn $function:ident(
            $($argument:ident: $kind:ty),* $(,)?
        ) -> c_int;)*
    })*) => {
        #[derive(Debug)]
        struct Api {
            $($($function: unsafe extern "C" fn($($kind),*) -> c_int,)*)*
            _libraries: [Library; 2],
        }

        impl Api {
            fn try_load(
                names: [&CStr; 2],
                directories: [Option<&OsStr>; 2],
            ) -> Result<Self, TensorError> {
                let [$($library),*] = [
                    Library::try_open(names[0], directories[0])?,
                    Library::try_open(names[1], directories[1])?,
                ];

                Ok(Self {
                    $($($function: {
                        let name = CStr::from_bytes_with_nul(
                            concat!(stringify!($function), "\0").as_bytes(),
                        ).expect("Rust identifier contains no nul");
                        let pointer = $library.symbol(name)?;
                        // SAFETY: each vendor symbol has the concrete ABI declared below;
                        // its validated nonnull address stays live with _libraries.
                        unsafe { std::mem::transmute::<
                            Handle, unsafe extern "C" fn($($kind),*) -> c_int,
                        >(pointer) }
                    },)*)*
                    _libraries: [$($library),*],
                })
            }
        }

        $($(
            $(#[$metadata])*
            /// # Safety
            /// The API must have loaded successfully; arguments obey the vendor ABI.
            #[inline]
            #[allow(clippy::too_many_arguments)] // Preserve the native launch ABI.
            pub(crate) unsafe fn $function($($argument: $kind),*) -> c_int {
                let api = API.get().expect("native calls follow CUDA library loading")
                    .as_ref().expect("native calls follow successful CUDA library loading");
                // SAFETY: the caller supplies the native preconditions; the static table
                // retains the libraries and the exact function signature.
                unsafe { (api.$function)($($argument),*) }
            }
        )*)*
    };
}

static API: OnceLock<Result<Api, TensorError>> = OnceLock::new();

pub(crate) fn load() -> Result<(), TensorError> {
    API.get_or_init(|| {
        let driver = std::env::var_os("CUDA_DRIVER_LIB_DIR");
        let nvrtc = std::env::var_os("CUDA_NVRTC_LIB_DIR");
        Api::try_load(
            [c"libcuda.so.1", c"libnvrtc.so.13"],
            [driver.as_deref(), nvrtc.as_deref()],
        )
    })
    .as_ref()
    .map(|_| ())
    .map_err(Clone::clone)
}

native_api! {
    driver {
        pub(crate) fn cuInit(flags: c_uint) -> c_int;
        pub(crate) fn cuDriverGetVersion(version: *mut c_int) -> c_int;
        pub(crate) fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
        pub(crate) fn cuCtxCreate_v2(context: *mut Handle, flags: c_uint, device: c_int) -> c_int;
        pub(crate) fn cuCtxDestroy_v2(context: Handle) -> c_int;
        pub(crate) fn cuCtxPushCurrent_v2(context: Handle) -> c_int;
        pub(crate) fn cuCtxPopCurrent_v2(context: *mut Handle) -> c_int;
        pub(crate) fn cuCtxSynchronize() -> c_int;
        pub(crate) fn cuModuleLoadData(module: *mut Handle, image: *const c_void) -> c_int;
        pub(crate) fn cuModuleLoadDataEx(
            module: *mut Handle,
            image: *const c_void,
            options: c_uint,
            names: *mut c_int,
            values: *mut *mut c_void,
        ) -> c_int;
        pub(crate) fn cuModuleUnload(module: Handle) -> c_int;
        pub(crate) fn cuFuncGetAttribute(
            value: *mut c_int,
            attribute: c_int,
            function: Handle,
        ) -> c_int;
        pub(crate) fn cuDeviceGetAttribute(
            value: *mut c_int,
            attribute: c_int,
            device: c_int,
        ) -> c_int;
        pub(crate) fn cuModuleGetFunction(
            function: *mut Handle,
            module: Handle,
            name: *const c_char,
        ) -> c_int;
        pub(crate) fn cuMemAlloc_v2(pointer: *mut Address, bytes: usize) -> c_int;
        pub(crate) fn cuMemAllocManaged(pointer: *mut Address, bytes: usize, flags: c_uint) -> c_int;
        pub(crate) fn cuMemFree_v2(pointer: Address) -> c_int;
        pub(crate) fn cuMemHostAlloc(pointer: *mut Handle, bytes: usize, flags: c_uint) -> c_int;
        pub(crate) fn cuMemFreeHost(pointer: Handle) -> c_int;
        pub(crate) fn cuPointerGetAttribute(
            data: *mut c_void,
            attribute: c_int,
            pointer: Address,
        ) -> c_int;
        pub(crate) fn cuDeviceCanAccessPeer(value: *mut c_int, device: c_int, peer: c_int) -> c_int;
        pub(crate) fn cuMemcpyHtoDAsync_v2(
            destination: Address,
            source: *const c_void,
            bytes: usize,
            stream: Handle,
        ) -> c_int;
        pub(crate) fn cuMemcpyDtoHAsync_v2(
            destination: *mut c_void,
            source: Address,
            bytes: usize,
            stream: Handle,
        ) -> c_int;
        pub(crate) fn cuMemcpyDtoDAsync_v2(
            destination: Address,
            source: Address,
            bytes: usize,
            stream: Handle,
        ) -> c_int;
        pub(crate) fn cuMemcpyPeerAsync(
            destination: Address,
            destination_context: Handle,
            source: Address,
            source_context: Handle,
            bytes: usize,
            stream: Handle,
        ) -> c_int;
        pub(crate) fn cuStreamCreate(stream: *mut Handle, flags: c_uint) -> c_int;
        pub(crate) fn cuStreamSynchronize(stream: Handle) -> c_int;
        pub(crate) fn cuStreamDestroy_v2(stream: Handle) -> c_int;
        pub(crate) fn cuEventCreate(event: *mut Handle, flags: c_uint) -> c_int;
        pub(crate) fn cuEventRecord(event: Handle, stream: Handle) -> c_int;
        pub(crate) fn cuEventSynchronize(event: Handle) -> c_int;
        pub(crate) fn cuEventQuery(event: Handle) -> c_int;
        pub(crate) fn cuEventDestroy_v2(event: Handle) -> c_int;
        /// Milliseconds (about 0.5 microsecond resolution) between two completed, timing-enabled
        /// events. `cuda.h` 13 maps this name to the identical-signature `_v2` entry point; both
        /// are exported by the 13.x driver.
        pub(crate) fn cuEventElapsedTime(milliseconds: *mut f32, start: Handle, end: Handle) -> c_int;
        pub(crate) fn cuGraphCreate(graph: *mut Handle, flags: c_uint) -> c_int;
        pub(crate) fn cuGraphAddKernelNode_v2(
            node: *mut Handle,
            graph: Handle,
            dependencies: *const Handle,
            dependency_count: usize,
            parameters: *const KernelNodeParams,
        ) -> c_int;
        pub(crate) fn cuGraphInstantiateWithFlags(
            executable: *mut Handle,
            graph: Handle,
            flags: u64,
        ) -> c_int;
        pub(crate) fn cuGraphExecKernelNodeSetParams_v2(
            executable: Handle,
            node: Handle,
            parameters: *const KernelNodeParams,
        ) -> c_int;
        pub(crate) fn cuGraphLaunch(executable: Handle, stream: Handle) -> c_int;
        pub(crate) fn cuGraphExecDestroy(executable: Handle) -> c_int;
        pub(crate) fn cuGraphDestroy(graph: Handle) -> c_int;
        pub(crate) fn cuLaunchKernel(
            function: Handle,
            grid_x: c_uint,
            grid_y: c_uint,
            grid_z: c_uint,
            block_x: c_uint,
            block_y: c_uint,
            block_z: c_uint,
            shared: c_uint,
            stream: Handle,
            parameters: *mut *mut c_void,
            extra: *mut *mut c_void,
        ) -> c_int;
    }

    nvrtc {
        pub(crate) fn nvrtcVersion(major: *mut c_int, minor: *mut c_int) -> c_int;
        pub(crate) fn nvrtcCreateProgram(
            program: *mut Handle,
            source: *const c_char,
            name: *const c_char,
            count: c_int,
            headers: *const *const c_char,
            names: *const *const c_char,
        ) -> c_int;
        pub(crate) fn nvrtcCompileProgram(
            program: Handle,
            count: c_int,
            options: *const *const c_char,
        ) -> c_int;
        pub(crate) fn nvrtcGetPTXSize(program: Handle, bytes: *mut usize) -> c_int;
        pub(crate) fn nvrtcGetPTX(program: Handle, output: *mut c_char) -> c_int;
        pub(crate) fn nvrtcGetProgramLogSize(program: Handle, bytes: *mut usize) -> c_int;
        pub(crate) fn nvrtcGetProgramLog(program: Handle, output: *mut c_char) -> c_int;
        pub(crate) fn nvrtcDestroyProgram(program: *mut Handle) -> c_int;
    }
}

pub(crate) fn check(code: i32, operation: &'static str) -> Result<(), TensorError> {
    if code == 0 {
        Ok(())
    } else {
        Err(crate::cuda::error(format!(
            "CUDA {operation} failed ({code})"
        )))
    }
}

#[cfg(test)]
mod tests;
