//! Optional whole-mapping host backing, with original extent ownership.
//!
//! Host allocator extension boundary (v0.4): [`HostAllocator`] plans backing on
//! a pool miss. Global backing uses the padded layout from `headers::host_layout`;
//! VM backing adds interior-alignment slack and rounds the extent to whole pages
//! in [`HostAllocator::mapping_bytes`]. The pool reserves that full charge before
//! [`crate::memory::Block::allocate_backing`] acquires storage. Logical capacity
//! and initialized bytes do not include this padding or mapping slack.
//!
//! A block owns either the exact global pointer/layout or a [`Mapping`] with the
//! original OS base/extent. An aligned payload pointer may be interior; it is
//! never the mapping's release base. `Mapping::drop` releases the whole extent:
//! Unix passes the original base/bytes to `munmap`; Windows passes the original
//! reservation base and size zero to `VirtualFree(MEM_RELEASE)`.
//! See the [Unix release contract] and [Windows release contract].
//!
//! [Unix release contract]: https://man7.org/linux/man-pages/man2/munmap.2.html
//! [Windows release contract]: https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-virtualfree
//!
//! The first additional host allocator is the trigger for the memory subsystem
//! to replace these coordinated choices with an internal allocation plan and
//! owning origin coupling charge, acquisition and exact release data. That
//! change must cover over-alignment, empty requests, refusal before acquisition,
//! rollback and cross-thread last drop with a counting origin. Keep the global
//! representation compact and origin dispatch at acquisition/final release;
//! warm reuse and numeric loops must not gain allocator dispatch. A public
//! allocator trait requires a concrete downstream allocator consumer first.
//!
//! Existing contract coverage is `memory::vm::tests::` (including
//! `vm_origin_survives_pool_and_cross_thread_last_lease`) and the pool's
//! `warm_header_reuses_without_churn` control, which reports the target header
//! size. VM native execution evidence is Linux x86-64 GNU/WSL2 (A1); Windows,
//! Darwin and Linux AArch64 retain the HW56 native-validation scope.
use std::alloc::Layout;
use std::ptr::NonNull;

use crate::TensorError;

mod release;
pub(crate) use release::observe_release;
use release::release_extent;

/// Host backing provider. Ordinary Rust allocation is the default.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum HostAllocatorKind {
    #[default]
    /// Use the ordinary Rust global allocator for host backing.
    Global,
    /// Use OS mappings when padded backing size reaches `min_bytes`.
    /// Pool size-class rounding precedes this comparison.
    ///
    /// For example, `min_bytes: 1 << 24` selects 16 MiB blocks; this is only an
    /// example, not a recommended threshold. Mapping failure returns an error.
    /// Available on Linux x86-64/AArch64, macOS and Windows with 64-bit pointers
    /// and the default target ABI. GNU x32 is excluded. On other targets that
    /// support the core crate, explicit selection returns
    /// [`crate::ErrorKind::Allocation`] at runtime construction regardless of
    /// `min_bytes`; Global allocation remains available.
    /// Failed releases do not panic or retry an uncertain OS operation. Their
    /// charge stays installed while the pool lives; uncertain backing is
    /// abandoned until process exit. The first eight failures per process are
    /// reported to stderr with the original base, extent and OS error code.
    VirtualMemory {
        /// Minimum padded backing size in bytes that selects an OS mapping.
        min_bytes: usize,
    },
}

/// Installed provider and immutable OS allocation facts.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct HostAllocator {
    kind: HostAllocatorKind,
    page: usize,
    granularity: usize,
}

impl HostAllocator {
    pub(crate) const GLOBAL: Self = Self {
        kind: HostAllocatorKind::Global,
        page: 0,
        granularity: 0,
    };

    pub(crate) fn new(kind: HostAllocatorKind) -> Result<Self, TensorError> {
        if kind == HostAllocatorKind::Global {
            return Ok(Self::GLOBAL);
        }

        let (page, granularity) = platform::geometry()?;

        if !page.is_power_of_two() || !granularity.is_power_of_two() || granularity < page {
            return Err(TensorError::allocation(
                "invalid OS virtual-memory geometry",
            ));
        }

        Ok(Self {
            kind,
            page,
            granularity,
        })
    }

    #[inline]
    pub(crate) const fn kind(self) -> HostAllocatorKind {
        self.kind
    }

    /// Full extent to reserve before acquisition, including interior alignment.
    pub(crate) fn mapping_bytes(self, layout: Layout) -> Result<Option<usize>, TensorError> {
        let HostAllocatorKind::VirtualMemory { min_bytes } = self.kind else {
            return Ok(None);
        };
        if layout.size() < min_bytes {
            return Ok(None);
        }

        let slack = layout.align().saturating_sub(self.granularity);
        let bytes = layout
            .size()
            .checked_add(slack)
            .and_then(|bytes| bytes.checked_add(self.page - 1))
            .map(|bytes| bytes & !(self.page - 1))
            .filter(|bytes| *bytes <= isize::MAX as usize)
            .ok_or_else(|| TensorError::allocation("virtual-memory extent overflowed"))?;

        Ok(Some(bytes))
    }
}

/// Original mapping extent, moved with its unique owning block.
#[derive(Debug)]
pub(crate) struct Mapping {
    base: NonNull<u8>,
    bytes: usize,
}

impl Mapping {
    pub(crate) fn allocate(bytes: usize) -> Result<Self, TensorError> {
        #[cfg(test)]
        if FAIL_MAPPING.with(|failure| failure.replace(false)) {
            return Err(TensorError::allocation(
                "injected virtual-memory acquisition failure",
            ));
        }

        Ok(Self {
            base: platform::allocate(bytes)?,
            bytes,
        })
    }

    #[inline]
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Process page size, the unit of mapping extents and protection changes.
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_abi = ""
    ))]
    pub(crate) fn page_size() -> Result<usize, TensorError> {
        platform::geometry().map(|(page, _)| page)
    }

    /// Base address of the mapping.
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_abi = ""
    ))]
    #[inline]
    pub(crate) fn base(&self) -> NonNull<u8> {
        self.base
    }

    /// Changes the whole mapping from read/write to read/execute. Executable code never
    /// shares a page with writable access: the transition is the only permission change.
    ///
    /// # Errors
    /// [`ErrorKind::Allocation`](crate::error::ErrorKind::Allocation) when the OS refuses the permission change (a hardened host
    /// may forbid executable anonymous memory); the mapping stays read/write and is still
    /// released by `Drop`.
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_abi = ""
    ))]
    pub(crate) fn seal_executable(&mut self) -> Result<(), TensorError> {
        #[cfg(test)]
        if FAIL_PROTECT.with(|failure| failure.replace(false)) {
            return Err(TensorError::allocation("injected mprotect failure"));
        }

        platform::protect_executable(self.base, self.bytes)
    }

    #[inline]
    pub(crate) fn aligned(&self, alignment: usize) -> NonNull<u8> {
        let address = self.base.as_ptr().addr();
        let offset = address.wrapping_neg() & (alignment - 1);

        // SAFETY: extent includes alignment slack; offset selects a live interior address.
        unsafe { NonNull::new_unchecked(self.base.as_ptr().add(offset)) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this is the unique original extent returned by the same OS provider.
        if let Err(failure) = unsafe { release_extent(self.base.as_ptr(), self.bytes) } {
            failure.report();
        }
    }
}
// SAFETY: a unique OS mapping can be freed on any thread; this object exposes no shared writes.
unsafe impl Send for Mapping {}

#[cfg(test)]
thread_local! {
    pub(crate) static FAIL_MAPPING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_abi = ""
    ))]
    pub(crate) static FAIL_PROTECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(all(target_pointer_width = "64", target_abi = "", any(
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
        target_os = "macos"
    )))]
    static NULL_MAPPING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(
    target_pointer_width = "64",
    target_abi = "",
    any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        target_os = "macos"
    )
))]
mod platform {
    use std::ffi::{c_int, c_void};
    use std::ptr::{self, NonNull};

    use crate::error::TensorError;
    use crate::memory::vm::release_extent;
    // The module's LP64 gate makes C long match Linux off_t. GNU x32 has a
    // 64-bit off_t but a 32-bit C long and must never reach this declaration.
    #[cfg(target_os = "linux")]
    type Offset = std::ffi::c_long;
    #[cfg(target_os = "macos")]
    type Offset = i64;
    unsafe extern "C" {
        fn getpagesize() -> c_int;
        fn mmap(
            address: *mut c_void,
            bytes: usize,
            protection: c_int,
            flags: c_int,
            descriptor: c_int,
            offset: Offset,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, bytes: usize) -> c_int;
        #[cfg(all(
            target_os = "linux",
            target_arch = "x86_64",
            target_pointer_width = "64",
            target_abi = ""
        ))]
        fn mprotect(address: *mut c_void, bytes: usize, protection: c_int) -> c_int;
    }

    /// `PROT_READ | PROT_EXEC`: the mapping's page-aligned base and length are the whole
    /// original extent, so the request is page aligned.
    #[cfg(all(
        target_os = "linux",
        target_arch = "x86_64",
        target_pointer_width = "64",
        target_abi = ""
    ))]
    pub(super) fn protect_executable(base: NonNull<u8>, bytes: usize) -> Result<(), TensorError> {
        // SAFETY: `base` and `bytes` are one live mapping this process owns; no reference
        // into it is used for writing after the call.
        let result = unsafe { mprotect(base.as_ptr().cast(), bytes, 1 | 4) };

        if result == 0 {
            Ok(())
        } else {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            Err(TensorError::allocation(format!(
                "mprotect to read/execute failed with OS code {code} for {bytes} bytes"
            )))
        }
    }

    pub(super) fn geometry() -> Result<(usize, usize), TensorError> {
        // SAFETY: getpagesize has no arguments and queries process page geometry.
        let page = unsafe { getpagesize() };

        if page <= 0 {
            return Err(TensorError::allocation("OS page-size query failed"));
        }

        Ok((page as usize, page as usize))
    }

    pub(super) fn allocate(bytes: usize) -> Result<NonNull<u8>, TensorError> {
        #[cfg(test)]
        if super::NULL_MAPPING.with(|null| null.replace(false)) {
            return finish_mapping(ptr::null_mut(), bytes);
        }

        #[cfg(target_os = "linux")]
        const ANONYMOUS: c_int = 0x20;
        #[cfg(target_os = "macos")]
        const ANONYMOUS: c_int = 0x1000;

        // SAFETY: nonzero bounded extent; anonymous private read/write mapping, no file/offset.
        let base = unsafe { mmap(ptr::null_mut(), bytes, 3, 2 | ANONYMOUS, -1, 0) };

        if base as isize == -1 {
            let code = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            return Err(TensorError::allocation(format!(
                "mmap failed with OS code {code} for {bytes} bytes"
            )));
        }

        finish_mapping(base.cast(), bytes)
    }

    fn finish_mapping(base: *mut u8, bytes: usize) -> Result<NonNull<u8>, TensorError> {
        // A successful null mapping cannot form Rust storage; release it rather than leak it.
        let Some(base) = NonNull::new(base) else {
            // SAFETY: mmap succeeded and returned this complete extent.
            if let Err(failure) = unsafe { release_extent(base.cast(), bytes) } {
                failure.report();
                return Err(TensorError::allocation(format!(
                    "mmap returned a null base; munmap failed with OS code {} for {bytes} bytes",
                    failure.os_code()
                )));
            }

            return Err(TensorError::allocation("mmap returned a null base"));
        };
        Ok(base)
    }

    /// # Safety
    /// `base` and `bytes` are the unique original extent returned by a successful
    /// `mmap`, including a null base, and have not been released before.
    pub(super) unsafe fn release(base: *mut u8, bytes: usize) -> std::io::Result<()> {
        // SAFETY: caller uniquely owns the original mmap extent.
        let result = unsafe { munmap(base.cast(), bytes) };

        if result == 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

#[cfg(all(target_os = "windows", target_pointer_width = "64", target_abi = ""))]
mod platform {
    use std::ffi::c_void;
    use std::mem::MaybeUninit;
    use std::ptr::{self, NonNull};

    use crate::error::TensorError;
    /// SYSTEM_INFO's anonymous union occupies one DWORD; remaining fields match Win32 ABI.
    #[repr(C)]
    struct SystemInfo {
        architecture: u32,
        page_size: u32,
        minimum_address: *mut c_void,
        maximum_address: *mut c_void,
        processor_mask: usize,
        processors: u32,
        processor_type: u32,
        allocation_granularity: u32,
        processor_level: u16,
        processor_revision: u16,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemInfo(info: *mut SystemInfo);
        fn VirtualAlloc(
            address: *mut c_void,
            bytes: usize,
            kind: u32,
            protection: u32,
        ) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, bytes: usize, kind: u32) -> i32;
        fn GetLastError() -> u32;
    }

    pub(super) fn geometry() -> Result<(usize, usize), TensorError> {
        let mut info = MaybeUninit::<SystemInfo>::uninit();

        // SAFETY: GetSystemInfo initializes the entire documented SYSTEM_INFO output.
        let info = unsafe {
            GetSystemInfo(info.as_mut_ptr());
            info.assume_init()
        };

        Ok((
            info.page_size as usize,
            info.allocation_granularity as usize,
        ))
    }

    pub(super) fn allocate(bytes: usize) -> Result<NonNull<u8>, TensorError> {
        // SAFETY: reserve and commit one nonzero extent at an OS-chosen base, PAGE_READWRITE.
        let base = unsafe { VirtualAlloc(ptr::null_mut(), bytes, 0x3000, 4) };

        NonNull::new(base.cast()).ok_or_else(|| {
            // SAFETY: reads this thread's error immediately after the failed VirtualAlloc.
            let code = unsafe { GetLastError() };
            TensorError::allocation(format!(
                "VirtualAlloc reserve/commit failed with OS code {code} for {bytes} bytes"
            ))
        })
    }

    /// # Safety
    /// `base` is the unique original reservation base returned by `allocate`,
    /// not released twice.
    pub(super) unsafe fn release(base: *mut u8, _bytes: usize) -> std::io::Result<()> {
        // SAFETY: original reservation base; MEM_RELEASE requires size zero and frees all pages.
        let result = unsafe { VirtualFree(base.cast(), 0, 0x8000) };

        if result != 0 {
            Ok(())
        } else {
            Err(std::io::Error::last_os_error())
        }
    }
}

#[cfg(not(all(
    target_pointer_width = "64",
    target_abi = "",
    any(
        all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ),
        target_os = "macos",
        target_os = "windows"
    )
)))]
mod platform {
    use std::ptr::NonNull;

    use crate::error::TensorError;
    pub(super) fn geometry() -> Result<(usize, usize), TensorError> {
        Err(TensorError::allocation(
            "virtual-memory host allocation is unsupported on this target ABI",
        ))
    }

    pub(super) fn allocate(_bytes: usize) -> Result<NonNull<u8>, TensorError> {
        Err(TensorError::allocation(
            "virtual-memory host allocation is unsupported on this target ABI",
        ))
    }

    /// # Safety
    /// Never called: the unsupported provider cannot be installed, so no extent exists.
    pub(super) unsafe fn release(_base: *mut u8, _bytes: usize) -> std::io::Result<()> {
        unreachable!("unsupported provider cannot be installed")
    }
}

#[cfg(test)]
mod tests;
