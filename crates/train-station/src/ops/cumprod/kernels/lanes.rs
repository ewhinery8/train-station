//! Cumprod VJP across independent rows. A row that contains zero stays scalar.
//!
//! The no-zero carry is `seed * output` in accumulator precision. Division is only
//! the published store, and half narrows on that store.

use crate::layout::Layout;
use crate::ops::cumsum::scan::{Accumulator, Row, ScanElement};
use crate::ops::shared::lane_ops::LaneOps;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::simd::Isa;
use crate::runtime::Runtime;

pub(in crate::ops::cumprod) struct Product<'a> {
    pub(in crate::ops::cumprod) seed: *const u8,
    pub(in crate::ops::cumprod) input: *const u8,
    pub(in crate::ops::cumprod) output: *const u8,
    pub(in crate::ops::cumprod) destination: *mut u8,
    pub(in crate::ops::cumprod) seed_layout: &'a Layout,
    pub(in crate::ops::cumprod) input_layout: &'a Layout,
    pub(in crate::ops::cumprod) output_layout: &'a Layout,
    pub(in crate::ops::cumprod) destination_layout: &'a Layout,
    pub(in crate::ops::cumprod) axis: usize,
    pub(in crate::ops::cumprod) extent: usize,
    pub(in crate::ops::cumprod) rows: usize,
    pub(in crate::ops::cumprod) runtime: &'a Runtime,
}

pub(in crate::ops::cumprod) fn launch<E: ScanElement>(view: &Product<'_>) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if let Some(isa) = choose::<E>(view.runtime, view.rows) {
        // SAFETY: `choose` returns only an ISA present in the runtime mask.
        unsafe {
            match isa {
                Isa::Sse => product_sse::<E>(view),
                Isa::Avx2 => product_avx2::<E>(view),
                Isa::Avx512 => product_avx512::<E>(view),
            }
        }
        return;
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let _ = view.runtime;
    product_rows::<E, E::Scalar>(view, 0, view.rows);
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
        unsafe fn $name<E: ScanElement>(view: &Product<'_>) {
            product_rows::<E, E::$lanes>(view, 0, view.rows);
        }
    };
}

specialist!(product_sse, "sse2", Sse);
specialist!(product_avx2, "avx2", Avx2);
specialist!(product_avx512, "avx512f", Avx512);

#[inline(always)]
fn product_rows<E: ScanElement, L: LaneOps<Elem = E>>(
    view: &Product<'_>,
    start: usize,
    end: usize,
) {
    let mut row = start;
    while end - row >= L::WIDTH {
        if clean::<E>(view, row, L::WIDTH) {
            product_group::<E, L>(view, row);
        } else {
            for lane in 0..L::WIDTH {
                scalar_row::<E>(view, row + lane);
            }
        }
        row += L::WIDTH;
    }

    if L::WIDTH > 1 && row < end {
        product_rows::<E, E::Scalar>(view, row, end);
    }
}

fn clean<E: ScanElement>(view: &Product<'_>, row: usize, width: usize) -> bool {
    for lane in 0..width {
        let input = Row::new(view.input_layout, view.axis, row + lane);
        for index in 0..view.extent {
            if input.read::<E>(view.input, index).widen() == E::Acc::ZERO {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
fn product_group<E: ScanElement, L: LaneOps<Elem = E>>(view: &Product<'_>, row: usize) {
    let mut seeds = [Row::new(view.seed_layout, view.axis, row); 16];
    let mut inputs = [Row::new(view.input_layout, view.axis, row); 16];
    let mut outputs = [Row::new(view.output_layout, view.axis, row); 16];
    let mut destinations = [Row::new(view.destination_layout, view.axis, row); 16];

    for lane in 0..L::WIDTH {
        seeds[lane] = Row::new(view.seed_layout, view.axis, row + lane);
        inputs[lane] = Row::new(view.input_layout, view.axis, row + lane);
        outputs[lane] = Row::new(view.output_layout, view.axis, row + lane);
        destinations[lane] = Row::new(view.destination_layout, view.axis, row + lane);
    }

    let mut carry = L::splat(E::ZERO);
    for index in (0..view.extent).rev() {
        let mut seed_values = [E::ZERO; 16];
        let mut input_values = [E::ZERO; 16];
        let mut output_values = [E::ZERO; 16];
        for lane in 0..L::WIDTH {
            seed_values[lane] = seeds[lane].read(view.seed, index);
            input_values[lane] = inputs[lane].read(view.input, index);
            output_values[lane] = outputs[lane].read(view.output, index);
        }

        // SAFETY: each local array has WIDTH initialized elements. Carry stays undivided.
        let (seed, input, output) = unsafe {
            (
                L::load(seed_values.as_ptr()),
                L::load(input_values.as_ptr()),
                L::load(output_values.as_ptr()),
            )
        };

        carry = carry.add(seed.mul(output));
        let gradient = carry.div(input);
        let mut published = [E::ZERO; 16];
        // SAFETY: published covers every lane; half narrows only this store.
        unsafe { gradient.store(published.as_mut_ptr()) };

        for lane in 0..L::WIDTH {
            destinations[lane].write(view.destination, index, published[lane]);
        }
    }
}

fn scalar_row<E: ScanElement>(view: &Product<'_>, row: usize) {
    let seed_row = Row::new(view.seed_layout, view.axis, row);
    let input_row = Row::new(view.input_layout, view.axis, row);
    let output_row = Row::new(view.output_layout, view.axis, row);
    let destination = Row::new(view.destination_layout, view.axis, row);

    product_row::<E>(
        view.extent,
        |index| {
            (
                seed_row.read::<E>(view.seed, index).widen(),
                input_row.read::<E>(view.input, index).widen(),
                output_row.read::<E>(view.output, index).widen(),
            )
        },
        |index, value| destination.write(view.destination, index, E::narrow(value)),
    );
}

fn product_row<E: ScanElement>(
    extent: usize,
    load: impl Fn(usize) -> (E::Acc, E::Acc, E::Acc),
    mut store: impl FnMut(usize, E::Acc),
) {
    let zero = E::Acc::ZERO;
    let one = E::Acc::ONE;
    let mut first = extent;
    let mut second = extent;
    for index in 0..extent {
        if load(index).1 == zero {
            if first == extent {
                first = index;
            } else {
                second = index;
                break;
            }
        }
    }

    let mut carry = zero;
    for index in (0..first).rev() {
        let (seed, input, output) = load(index);
        carry = carry + seed * output;
        store(index, carry / input);
    }
    if first == extent {
        return;
    }

    // Keep the suffix product separate from the prefix. At the first zero ATen reduces
    // suffix*seed, then multiplies by the saved prefix (no division by the zero).
    let mut suffix = one;
    let total = E::Acc::sum(extent, |index| {
        if index > first && index < second {
            suffix = suffix * load(index).1;
        }
        let seed = if index >= first && index < second {
            load(index).0
        } else {
            zero
        };
        // Masking the seed precedes multiplication, so an overflowing suffix still gives
        // Inf*0 after the second zero, as in ATen's masked product and reduction.
        suffix * seed
    });

    let prefix = if first == 0 { one } else { load(first - 1).2 };
    store(first, total * prefix);
    for index in first + 1..extent {
        store(index, zero);
    }
}
