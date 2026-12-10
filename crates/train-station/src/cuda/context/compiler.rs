//! Compilation of the authored CUDA module through NVRTC.
use std::ffi::CStr;

use crate::TensorError;
use crate::cuda::ffi::{self, check};

struct Program(ffi::Handle);
impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: exclusively owned live NVRTC program, destroyed exactly once.
        let _ = unsafe { ffi::nvrtcDestroyProgram(&mut self.0) };
    }
}

pub(super) fn compile() -> Result<Vec<u8>, TensorError> {
    let source = std::ffi::CString::new(include_str!("../kernels.cu"))
        .expect("authored source contains no nul");
    let mut raw = std::ptr::null_mut();
    // SAFETY: all strings/arrays remain live through synchronous NVRTC calls;
    // queried sizes bound writable Vec storage, and Program owns destruction.
    unsafe {
        check(
            ffi::nvrtcCreateProgram(
                &mut raw,
                source.as_ptr(),
                c"train_station.cu".as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            ),
            "NVRTC create",
        )?;
        let program = Program(raw);

        let options = [
            c"--gpu-architecture=compute_75",
            c"--fmad=false",
            c"--ftz=false",
            c"--std=c++17",
        ];
        let pointers = options.map(CStr::as_ptr);
        let code = ffi::nvrtcCompileProgram(program.0, pointers.len() as i32, pointers.as_ptr());

        if code != 0 {
            let mut bytes = 0;
            check(
                ffi::nvrtcGetProgramLogSize(program.0, &mut bytes),
                "NVRTC log size",
            )?;
            let mut log = vec![0u8; bytes];
            check(
                ffi::nvrtcGetProgramLog(program.0, log.as_mut_ptr().cast()),
                "NVRTC log",
            )?;
            return Err(crate::cuda::error(format!(
                "NVRTC compile failed ({code}): {}",
                String::from_utf8_lossy(&log)
            )));
        }

        let mut bytes = 0;
        check(
            ffi::nvrtcGetPTXSize(program.0, &mut bytes),
            "NVRTC PTX size",
        )?;
        let mut image = vec![0; bytes];
        check(
            ffi::nvrtcGetPTX(program.0, image.as_mut_ptr().cast()),
            "NVRTC PTX",
        )?;

        Ok(image)
    }
}
