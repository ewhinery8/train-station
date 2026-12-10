//! The audited x86-64 boundary of the native emitter: executable-memory transitions, the entry
//! that owns the mapping, operand binding and the call into emitted code. The encoding lives
//! in `asm`, operand gathering in `gather`.
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::kernel::{KernelInput, KernelOutput};
use crate::memory::vm::{Mapping, observe_release};
use crate::plan::native::asm::Assembler;
use crate::plan::native::gather::{
    BLOCK, BLOCK_COLUMNS, BLOCK_MIN_ELEMENTS, BLOCK_ROWS, Block, Source, TILE,
};
use crate::plan::native::{MAX_AXES, NativeProbe, NativeTier};
use crate::plan::{Applicability, Generation, GenerationRequest};
use crate::{ErrorKind, F32_DTYPE, NativeEntry, TensorError};

/// Signature of the emitted function: three input addresses, the output address and the
/// element count, in the System V integer argument registers rdi, rsi, rdx, rcx, r8.
/// The parent module admits only Linux LP64: every address and the count is 64 bits.
type Emitted = unsafe extern "sysv64" fn(*const f32, *const f32, *const f32, *mut f32, usize);

/// Why no entry was built: a clean decline or a real failure. Either way the complete
/// fallback runs; the native error that caused it is kept for the opt-in probe.
pub(super) enum Refusal {
    /// A host that refuses executable memory, with the OS error that said so.
    Declined(&'static str, TensorError),
    Failed(TensorError),
}

/// Keeps the first native cause in the probe, where a deployment can read it. The compile
/// report records only the decline reason and the error kind, so this is the one place the
/// message, and the OS code it carries, survives.
fn record_cause(probe: Option<&Arc<NativeProbe>>, summary: &str, cause: &TensorError) {
    if let Some(probe) = probe {
        probe
            .refusal
            .get_or_init(|| format!("{summary}: {}", cause.message()).into());
    }
}

#[cfg(test)]
thread_local! {
    /// Test-only emission failure, consumed by the next emission on this thread.
    pub(super) static FAIL_EMISSION: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

pub(super) fn generate(
    request: &GenerationRequest<'_>,
    probe: Option<&Arc<NativeProbe>>,
) -> Result<Generation, TensorError> {
    let features = request.cpu_features();

    let tier = if features.avx2() {
        NativeTier::Avx2
    } else if features.sse2() {
        NativeTier::Sse2
    } else {
        return Ok(Generation::Declined(
            "the catalog permits no instruction set the emitter targets",
        ));
    };

    if request.region().inputs()[0].layout.rank() > MAX_AXES {
        return Ok(Generation::Declined("rank is above the gather bound"));
    }

    match build(tier, probe) {
        Ok(entry) => Ok(Generation::Built(
            request.native(entry, Applicability { packed_only: false })?,
        )),
        Err(Refusal::Declined(reason, cause)) => {
            record_cause(probe, reason, &cause);
            Ok(Generation::Declined(reason))
        }
        Err(Refusal::Failed(failure)) => {
            record_cause(probe, "the native build failed", &failure);
            Err(failure)
        }
    }
}

/// Emits, maps, seals and wraps the code for `tier`. Every failure after the mapping
/// exists drops it, attempting to release the original extent once.
pub(super) fn build(
    tier: NativeTier,
    probe: Option<&Arc<NativeProbe>>,
) -> Result<EmittedCode, Refusal> {
    let image = emit(tier).map_err(Refusal::Failed)?;

    if let Some(probe) = probe {
        // The image of a tier is deterministic; the first one is kept for inspection.
        let _ = probe.images[tier.ordinal()].set(image.as_slice().into());
    }

    let code = CodeImage::install(&image, probe)?;

    // SAFETY: `install` wrote a complete function at offset zero following the
    // `Emitted` signature and sealed the mapping read/execute; the mapping lives in the
    // same `EmittedCode` as this pointer, so the pointer cannot outlive it.
    let function =
        unsafe { std::mem::transmute::<*const u8, Emitted>(code.base().as_ptr().cast_const()) };

    Ok(EmittedCode {
        code,
        function,
        tier,
        probe: probe.cloned(),
    })
}

/// An owned anonymous mapping holding emitted code, executable once sealed.
struct CodeImage {
    mapping: Option<Mapping>,
    probe: Option<Arc<NativeProbe>>,
}

// SAFETY: after `install` the mapping is read/execute and never written; sharing the
// address across threads only reads and executes immutable bytes. `Mapping` is `Send`.
unsafe impl Sync for CodeImage {}

impl CodeImage {
    /// Maps writable pages, copies `image`, then changes them to read/execute.
    fn install(image: &[u8], probe: Option<&Arc<NativeProbe>>) -> Result<Self, Refusal> {
        let page = Mapping::page_size().map_err(Refusal::Failed)?;
        let bytes = image.len().div_ceil(page).max(1) * page;
        let mapping = Mapping::allocate(bytes).map_err(Refusal::Failed)?;

        // SAFETY: the fresh private mapping is writable, at least `image.len()` bytes
        // long and exclusively owned here; source and destination cannot overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(image.as_ptr(), mapping.base().as_ptr(), image.len());
        }

        if let Some(probe) = probe {
            probe.mapped.fetch_add(1, Ordering::Relaxed);
            probe
                .address
                .store(mapping.base().as_ptr().addr(), Ordering::Relaxed);
        }

        // From here `code` owns the mapping, including cleanup after a refusal.
        let mut code = Self {
            mapping: Some(mapping),
            probe: probe.cloned(),
        };
        code.mapping
            .as_mut()
            .map_or(Ok(()), Mapping::seal_executable)
            .map_err(|cause| {
                Refusal::Declined("the host does not permit executable memory", cause)
            })?;

        Ok(code)
    }

    #[inline]
    fn base(&self) -> std::ptr::NonNull<u8> {
        self.mapping
            .as_ref()
            .expect("a code image owns its mapping until dropped")
            .base()
    }

    #[inline]
    fn bytes(&self) -> usize {
        self.mapping.as_ref().map_or(0, Mapping::bytes)
    }
}

impl Drop for CodeImage {
    fn drop(&mut self) {
        let Some(mapping) = self.mapping.take() else {
            return;
        };

        if let Some(probe) = &self.probe {
            let extent = (mapping.base().as_ptr().cast_const(), mapping.bytes());
            // Mapping reports failed releases without panicking or retrying.
            if observe_release(extent, || drop(mapping)).1 {
                probe.released.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            drop(mapping);
        }
    }
}

/// The owner of one emitted function: the callable pointer lives exactly as long as the
/// mapping it points into.
pub(super) struct EmittedCode {
    code: CodeImage,
    function: Emitted,
    tier: NativeTier,
    probe: Option<Arc<NativeProbe>>,
}

impl fmt::Debug for EmittedCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NativeEntry")
            .field("tier", &self.tier)
            .field("mapped_bytes", &self.code.bytes())
            .finish()
    }
}

// SAFETY: `run` validates every operand (F32 inputs and one fresh contiguous F32 output
// of one shape) before any access. Packed operands are read in place and every other
// operand is gathered through its own signed byte strides, reaching only scalars its layout
// addresses. The emitted loop then reads `n` floats behind each address and writes `n`
// floats behind the fresh output address and nothing else; it computes one strict add and
// one strict multiply per element (no FMA, no reassociation), retains no pointer, spawns
// nothing and runs inline on the one admitted worker. The entry owns its code mapping and
// unmaps it in `Drop`, which runs after the last executable and invocation reference.
unsafe impl NativeEntry for EmittedCode {
    fn run(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [KernelOutput<'_>],
    ) -> Result<(), TensorError> {
        let bound = bind(inputs, outputs)?;

        if let Some(probe) = &self.probe {
            probe.runs[self.tier.ordinal()].fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            probe.pause();
        }

        if bound.elements == 0 {
            return Ok(());
        }

        if bound.sources.iter().all(|source| source.packed) {
            let [left, right, scale] = bound.sources.map(|source| source.origin.cast::<f32>());

            // SAFETY: `bind` verified `elements` floats behind every address; the code is
            // sealed executable and mapped for the lifetime of `self`.
            unsafe { (self.function)(left, right, scale, bound.output, bound.elements) };

            return Ok(());
        }

        // SAFETY: forwarded from `bind`: every source reaches initialized scalars through
        // its layout and the output holds `elements` floats.
        unsafe {
            if bound.column_strided() {
                self.run_blocks(&bound);
            } else {
                self.run_tiles(&bound);
            }
        }

        Ok(())
    }

    #[inline]
    fn code_bytes(&self) -> usize {
        self.code.bytes()
    }
}

impl EmittedCode {
    /// Runs the emitted loop over tiles of at most [`TILE`] elements: packed operands are
    /// read in place, every other operand is first gathered into a stack tile.
    ///
    /// # Safety
    /// Every source reaches initialized F32 scalars through its strides for the whole
    /// shape, and the output holds `elements` writable floats.
    unsafe fn run_tiles(&self, bound: &Bound<'_>) {
        let mut staging = [[std::mem::MaybeUninit::<f32>::uninit(); TILE]; 3];
        let mut start = 0;

        while start < bound.elements {
            let length = (bound.elements - start).min(TILE);
            let mut pointers = [std::ptr::null::<f32>(); 3];

            for ((pointer, source), tile) in pointers
                .iter_mut()
                .zip(&bound.sources)
                .zip(staging.iter_mut())
            {
                *pointer = if source.packed {
                    // SAFETY: the tile lies inside this packed operand.
                    unsafe { source.origin.cast::<f32>().add(start) }
                } else {
                    // SAFETY: forwarded; the tile holds `length` writable floats.
                    unsafe {
                        source.tile(
                            (bound.shape, start..start + length),
                            tile.as_mut_ptr().cast(),
                        )
                    }
                };
            }

            // SAFETY: each pointer addresses `length` initialized floats and the output
            // tile lies inside the fresh output.
            unsafe {
                (self.function)(
                    pointers[0],
                    pointers[1],
                    pointers[2],
                    bound.output.add(start),
                    length,
                );
            }

            start += length;
        }
    }
}

impl EmittedCode {
    /// Runs the emitted loop over blocks of [`BLOCK_ROWS`] by [`BLOCK_COLUMNS`] elements of
    /// the last two axes. Every operand is gathered into a stack block (each in its own
    /// memory order, so a transposed operand reads one cache line per column for all the
    /// rows of the block), the loop computes the block contiguously and the result rows are
    /// copied into the output.
    ///
    /// # Safety
    /// Every source reaches initialized F32 scalars through its strides for the whole
    /// shape, the shape has at least two axes, and the output holds `elements` floats.
    unsafe fn run_blocks(&self, bound: &Bound<'_>) {
        let axes = bound.shape.len();
        let (rows, columns) = (bound.shape[axes - 2], bound.shape[axes - 1]);
        let mut staging = [[std::mem::MaybeUninit::<f32>::uninit(); BLOCK]; 4];

        for plane in 0..bound.elements / (rows * columns) {
            let offsets = bound
                .sources
                .each_ref()
                .map(|source| source.plane(bound.shape, plane));

            for first_row in (0..rows).step_by(BLOCK_ROWS) {
                for first_column in (0..columns).step_by(BLOCK_COLUMNS) {
                    let block = Block {
                        first_row,
                        first_column,
                        rows: (rows - first_row).min(BLOCK_ROWS),
                        columns: (columns - first_column).min(BLOCK_COLUMNS),
                    };

                    let [left, right, scale, result] = staging
                        .each_mut()
                        .map(|tile| tile.as_mut_ptr().cast::<f32>());

                    for ((source, offset), tile) in
                        bound.sources.iter().zip(offsets).zip([left, right, scale])
                    {
                        // SAFETY: forwarded; the block holds `rows * columns` floats.
                        unsafe { source.block((offset, block), tile) };
                    }

                    // SAFETY: the three blocks were just filled with `rows * columns`
                    // floats and the result block holds as many.
                    unsafe {
                        (self.function)(left, right, scale, result, block.rows * block.columns);
                    }

                    for row in 0..block.rows {
                        // SAFETY: row `first_row + row` lies in this plane of the fresh
                        // output; the source and destination runs cannot overlap.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                result.add(row * block.columns),
                                bound.output.add(
                                    plane * rows * columns
                                        + (first_row + row) * columns
                                        + first_column,
                                ),
                                block.columns,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
impl NativeProbe {
    /// Blocks the calling invocation, when armed, until released (deadline-bounded).
    fn pause(&self) {
        if !self.hold.armed.load(Ordering::SeqCst) {
            return;
        }
        self.hold.entered.store(true, Ordering::SeqCst);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !self.hold.release.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "paused invocation was never released"
            );
            std::thread::yield_now();
        }
    }
}

fn violation(message: &'static str) -> TensorError {
    TensorError::new(ErrorKind::Execution, message)
}

/// The operands and common shape of one call.
struct Bound<'a> {
    sources: [Source<'a>; 3],
    shape: &'a [usize],
    output: *mut f32,
    elements: usize,
}

impl Bound<'_> {
    /// Whether a large output has a gathered operand of two or more axes that steps a cache
    /// line or more between adjacent elements of its last axis (a transposed view): such
    /// operands are gathered by blocks of rows and columns instead of one row-major tile at
    /// a time.
    fn column_strided(&self) -> bool {
        self.shape.len() >= 2
            && self.elements >= BLOCK_MIN_ELEMENTS
            && self.sources.iter().any(|source| {
                !source.packed && source.strides[self.shape.len() - 1].unsigned_abs() >= 64
            })
    }
}

/// Checks that this call matches the entry's contract (three F32 inputs of the output's
/// shape, any signed strides, and one fresh contiguous F32 output) and resolves addresses.
fn bind<'layout>(
    inputs: &[KernelInput<'layout>],
    outputs: &mut [KernelOutput<'_>],
) -> Result<Bound<'layout>, TensorError> {
    let [output] = outputs else {
        return Err(violation("entry produces exactly one output"));
    };

    let (spec, pointer) = (output.spec(), output.as_mut_ptr());
    let mismatch = || violation("operands do not match the native add-mul entry");

    if inputs.len() != 3
        || spec.dtype != F32_DTYPE.identity()
        || !spec.layout.is_contiguous()
        || spec.layout.rank() == 0
        || spec.layout.rank() > MAX_AXES
    {
        return Err(mismatch());
    }

    let shape = inputs[0].spec().layout.shape();
    let mut sources = [(); 3].map(|()| Source {
        origin: std::ptr::null(),
        strides: &[],
        packed: false,
    });

    for (source, input) in sources.iter_mut().zip(inputs) {
        let operand = input.spec();
        if operand.dtype != F32_DTYPE.identity() || operand.layout.shape() != spec.layout.shape() {
            return Err(mismatch());
        }
        *source = Source {
            // SAFETY: the byte offset stays inside the input span the layout validated.
            origin: unsafe { input.as_ptr().add(operand.layout.byte_offset()) },
            strides: operand.layout.byte_strides(),
            packed: operand.layout.is_contiguous(),
        };
    }

    Ok(Bound {
        sources,
        shape,
        // SAFETY: the byte offset stays inside the output allocation, which covers its layout.
        output: unsafe { pointer.add(spec.layout.byte_offset()) }.cast(),
        elements: spec.layout.numel(),
    })
}

/// Emits the machine code image of `tier`: the function at offset zero, then constants.
fn emit(tier: NativeTier) -> Result<Vec<u8>, TensorError> {
    #[cfg(test)]
    if FAIL_EMISSION.with(|failure| failure.replace(false)) {
        return Err(TensorError::catalog("injected emission failure"));
    }

    let mut assembler = Assembler::default();
    match tier {
        NativeTier::Avx2 => assembler.avx2_body(),
        NativeTier::Sse2 => assembler.sse2_body(),
    }

    assembler.finish()
}
