//! Reverse cumulative sum across independent rows. One row keeps the scalar carry.

use crate::layout::Layout;
use crate::ops::cumsum::scan::{Row, ScanElement};
use crate::ops::shared::lane_ops::LaneOps;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;
use crate::runtime::Runtime;

pub(super) struct Reverse<'a> {
    pub(super) source: *const u8,
    pub(super) destination: *mut u8,
    pub(super) source_layout: &'a Layout,
    pub(super) destination_layout: &'a Layout,
    pub(super) axis: usize,
    pub(super) extent: usize,
    pub(super) rows: usize,
    pub(super) runtime: &'a Runtime,
}

pub(super) fn launch<E: ScanElement>(view: &Reverse<'_>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = choose::<E>(view.runtime, view.rows) {
        // SAFETY: `choose` returns only an ISA present in the runtime mask.
        unsafe {
            match isa {
                Isa::Sse => reverse_sse::<E>(view),
                Isa::Avx2 => reverse_avx2::<E>(view),
                Isa::Avx512 => reverse_avx512::<E>(view),
            }
        }
        return;
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = view.runtime;
    rows::<E, E::Scalar>(view, 0, view.rows);
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn choose<E: ScanElement>(runtime: &Runtime, count: usize) -> Option<Isa> {
    let features = runtime.cpu_features();
    [Isa::Avx2, Isa::Avx512, Isa::Sse].into_iter().find(|isa| {
        let width = match isa {
            Isa::Sse => E::Sse::WIDTH,
            Isa::Avx2 => E::Avx2::WIDTH,
            Isa::Avx512 => E::Avx512::WIDTH,
        };
        width > 1 && count >= width && features.contains_isa(*isa)
    })
}

macro_rules! specialist {
    ($name:ident, $feature:literal, $lanes:ident) => {
        /// # Safety
        /// The named target feature is available and `view` covers its rows.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[target_feature(enable = $feature)]
        unsafe fn $name<E: ScanElement>(view: &Reverse<'_>) {
            rows::<E, E::$lanes>(view, 0, view.rows);
        }
    };
}

specialist!(reverse_sse, "sse2", Sse);
specialist!(reverse_avx2, "avx2", Avx2);
specialist!(reverse_avx512, "avx512f", Avx512);

#[inline(always)]
fn rows<E: ScanElement, L: LaneOps<Elem = E>>(view: &Reverse<'_>, start: usize, end: usize) {
    let mut row = start;
    while end - row >= L::WIDTH {
        let mut sources = [Row::new(view.source_layout, view.axis, row); 16];
        let mut destinations = [Row::new(view.destination_layout, view.axis, row); 16];
        for lane in 0..L::WIDTH {
            sources[lane] = Row::new(view.source_layout, view.axis, row + lane);
            destinations[lane] = Row::new(view.destination_layout, view.axis, row + lane);
        }

        let mut carry = L::splat(E::ZERO);
        for index in (0..view.extent).rev() {
            let mut values = [E::ZERO; 16];
            for lane in 0..L::WIDTH {
                values[lane] = sources[lane].read(view.source, index);
            }

            // SAFETY: the first WIDTH lanes are initialized. The carry register is not reloaded.
            let loaded = unsafe { L::load(values.as_ptr()) };
            carry = carry.add(loaded);
            let mut published = [E::ZERO; 16];
            // SAFETY: published covers every lane; half narrows only this store.
            unsafe { carry.store(published.as_mut_ptr()) };

            for lane in 0..L::WIDTH {
                destinations[lane].write(view.destination, index, published[lane]);
            }
        }

        row += L::WIDTH;
    }

    if L::WIDTH > 1 && row < end {
        rows::<E, E::Scalar>(view, row, end);
    }
}
