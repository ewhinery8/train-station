//! Direct register tiles for equal dense column-major F32 inputs and packed output.

use super::AddBody;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, ConfigurationQuery, ConfigurationSet, IsaLane,
    KernelCall, KernelConfiguration, PackingChoice, PartitionMode, ResourceRequirements,
    TailStrategy, Traversal, WorkFacts,
};
use crate::layout::Layout;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::cpu::elementwise_configs;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lane_ops::repair_nan;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::LaneMask;
use crate::ops::shared::lanes::{F32x1, Lanes};

#[inline]
fn tile(lane: IsaLane) -> Option<(&'static str, usize)> {
    match lane {
        IsaLane::Sse => Some(("serial-transpose4x4", 4)),
        IsaLane::Avx2 => Some(("serial-transpose8x8", 8)),
        _ => None,
    }
}

fn dense_columns(input: &Layout, output: &Layout) -> bool {
    input.shape() == output.shape()
        && input.element_stride() == 4
        && input.byte_strides() == [4, (output.shape()[0] * 4) as isize]
}

#[inline]
pub(super) fn configurations(query: ConfigurationQuery<'_>, lane: IsaLane) -> ConfigurationSet {
    let mut set = elementwise_configs(query, lane);
    let Some((name, width)) = tile(lane) else {
        return set;
    };

    let signature = query.signature();
    let output = signature.outputs[0].layout;
    if output.rank() != 2
        || output.shape().iter().any(|&axis| axis < width)
        || !signature
            .inputs
            .iter()
            .all(|input| dense_columns(input.layout, output))
    {
        return set;
    }
    let work = set.as_slice()[0].work();
    let configuration = KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new(name, "1.0.0"),
        resources: ResourceRequirements::new(1),
        isa: lane,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: Traversal::StridedDirect,
        replay: true,
        tiles: (width as u16, width as u16, 0),
        mr: width as u16,
        nr: width as u16,
        partition: PartitionMode::Static,
        work: WorkFacts::analytical(
            (
                output.numel() as u64,
                work.logical_bytes(),
                work.issued_bytes(),
                work.cache_bytes(),
            ),
            (4, width as u16, width as u16),
            false,
        ),
    })
    .expect("complete direct transpose schedule");

    // Keep the scalar traversal available for an exact forced configuration.
    let old = set.as_slice()[0].for_force();
    set = ConfigurationSet::EMPTY;
    set.push(configuration);
    set.push(old);

    set
}

#[inline]
pub(super) fn run(call: &mut KernelCall<'_>) -> bool {
    let Some(configuration) = call.configuration() else {
        return false;
    };
    if configuration.traversal() != Traversal::StridedDirect {
        return false;
    }
    let Some((_, width)) = tile(configuration.isa()) else {
        return false;
    };

    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    let left = call.inputs()[0];
    let right = call.inputs()[1];
    let output = &mut call.outputs()[0];
    let shape = output.spec().layout.shape();
    let (rows, columns) = (shape[0], shape[1]);

    // SAFETY: this named configuration admits initialized dense F32 columns,
    // disjoint packed output, and a host-gated ISA. Unaligned offsets are allowed.
    unsafe {
        let lhs = left
            .as_ptr()
            .add(left.spec().layout.byte_offset())
            .cast::<f32>();
        let rhs = right
            .as_ptr()
            .add(right.spec().layout.byte_offset())
            .cast::<f32>();
        let dest = output.as_mut_ptr().cast::<f32>();

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        match width {
            8 => transpose8((lhs, rhs, dest), (rows, columns)),
            _ => transpose4((lhs, rhs, dest), (rows, columns)),
        }
        cleanup((lhs, rhs, dest), (rows, columns), width);
    }

    true
}

/// # Safety
/// Dense initialized column-major inputs and exclusive packed output; tiled
/// prefixes are already initialized and only untiled boundary elements are written.
unsafe fn cleanup(bases: (*const f32, *const f32, *mut f32), shape: (usize, usize), width: usize) {
    let (left, right, output) = bases;
    let (rows, columns) = shape;
    let tiled_rows = rows / width * width;
    let tiled_columns = columns / width * width;

    for row in 0..rows {
        let start = if row < tiled_rows { tiled_columns } else { 0 };
        for column in start..columns {
            let input = column * rows + row;
            // SAFETY: each boundary element is inside the validated spans;
            // byte-offset layouts need not align to f32.
            unsafe {
                output
                    .add(row * columns + column)
                    .write_unaligned(f32::from_bits(
                        AddBody
                            .apply(
                                F32x1::from_bits(left.add(input).read_unaligned().to_bits()),
                                F32x1::from_bits(right.add(input).read_unaligned().to_bits()),
                            )
                            .to_bits(),
                    ));
            }
        }
    }
}

#[cfg(target_arch = "x86")]
use core::arch::x86::{
    _MM_TRANSPOSE4_PS, _mm_castsi128_ps, _mm_storeu_ps, _mm256_castsi256_ps,
    _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_unpackhi_ps,
    _mm256_unpacklo_ps,
};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    _MM_TRANSPOSE4_PS, _mm_castsi128_ps, _mm_storeu_ps, _mm256_castsi256_ps,
    _mm256_permute2f128_ps, _mm256_shuffle_ps, _mm256_storeu_ps, _mm256_unpackhi_ps,
    _mm256_unpacklo_ps,
};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::lanes::{F32x4, F32x8};

/// # Safety
/// Every column addresses one complete initialized lane-width input span.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn tile_sums<L: TileRepair<COLUMNS>, const COLUMNS: usize>(
    bases: (*const f32, *const f32),
    addressing: (usize, usize),
) -> [L; COLUMNS] {
    let (left, right) = bases;
    let (start, rows) = addressing;

    // SAFETY: the caller admits only complete tiles; loads support byte offsets.
    let values: [L; COLUMNS] = core::array::from_fn(|lane| unsafe {
        let index = start + lane * rows;
        L::load(left.add(index)).add(L::load(right.add(index)))
    });

    let mut nan = L::Mask::none();
    for value in &values {
        nan = nan.or(value.cmpne(*value));
    }

    if nan.any() {
        // An outlined ISA-safe repair prevents finite tiles from retaining all
        // input vectors across the exceptional branch.
        let mut repaired = values;
        // SAFETY: the caller admitted this lane ISA and complete input columns.
        unsafe { L::repair_tile(bases, addressing, &mut repaired) };
        return repaired;
    }

    values
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
trait TileRepair<const COLUMNS: usize>: Lanes {
    /// # Safety
    /// The host supports this lane ISA and each input column is initialized.
    unsafe fn repair_tile(
        bases: (*const f32, *const f32),
        addressing: (usize, usize),
        values: &mut [Self; COLUMNS],
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl TileRepair<4> for F32x4 {
    /// # Safety
    /// The `TileRepair::repair_tile` contract: the host supports this lane ISA and each input
    /// column is initialized.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "sse2")]
    unsafe fn repair_tile(
        bases: (*const f32, *const f32),
        addressing: (usize, usize),
        values: &mut [Self; 4],
    ) {
        // SAFETY: this SSE2 function receives complete initialized columns.
        unsafe { repair_columns(bases, addressing, values) };
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
impl TileRepair<8> for F32x8 {
    /// # Safety
    /// The `TileRepair::repair_tile` contract: the host supports this lane ISA and each input
    /// column is initialized.
    #[cold]
    #[inline(never)]
    #[target_feature(enable = "avx2")]
    unsafe fn repair_tile(
        bases: (*const f32, *const f32),
        addressing: (usize, usize),
        values: &mut [Self; 8],
    ) {
        // SAFETY: this AVX2 function receives complete initialized columns.
        unsafe { repair_columns(bases, addressing, values) };
    }
}

/// # Safety
/// Every column addresses initialized inputs; the caller admits the lane ISA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
unsafe fn repair_columns<L: Lanes, const COLUMNS: usize>(
    bases: (*const f32, *const f32),
    addressing: (usize, usize),
    values: &mut [L; COLUMNS],
) {
    let (left, right) = bases;
    let (start, rows) = addressing;

    for (lane, sum) in values.iter_mut().enumerate() {
        let mask = sum.cmpne(*sum);
        if mask.any() {
            let index = start + lane * rows;
            // SAFETY: only exceptional columns are reread within this tile.
            *sum = unsafe {
                repair_nan(
                    (L::load(left.add(index)), L::load(right.add(index))),
                    *sum,
                    mask,
                )
            };
        }
    }
}

/// # Safety
/// Host SSE2; valid dense columns and packed output. Only complete 4×4 tiles are touched.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "sse2")]
unsafe fn transpose4(bases: (*const f32, *const f32, *mut f32), shape: (usize, usize)) {
    let (left, right, output) = bases;
    let (rows, columns) = shape;

    for row in (0..rows / 4 * 4).step_by(4) {
        for column in (0..columns / 4 * 4).step_by(4) {
            // SAFETY: each load/store covers one complete initialized/disjoint
            // tile row; loadu/storeu permit arbitrary byte offsets.
            unsafe {
                let values = tile_sums::<F32x4, 4>((left, right), (column * rows + row, rows))
                    .map(|value| _mm_castsi128_ps(value.to_bits()));
                let (mut first, mut second, mut third, mut fourth) =
                    (values[0], values[1], values[2], values[3]);

                _MM_TRANSPOSE4_PS(&mut first, &mut second, &mut third, &mut fourth);

                for (lane, value) in [first, second, third, fourth].into_iter().enumerate() {
                    _mm_storeu_ps(output.add((row + lane) * columns + column), value);
                }
            }
        }
    }
}

/// # Safety
/// Host AVX2; valid dense columns and packed output. Only complete 8×8 tiles are touched.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn transpose8(bases: (*const f32, *const f32, *mut f32), shape: (usize, usize)) {
    let (left, right, output) = bases;
    let (rows, columns) = shape;

    for row in (0..rows / 8 * 8).step_by(8) {
        for column in (0..columns / 8 * 8).step_by(8) {
            // SAFETY: full input columns fit their initialized spans, and output
            // tile rows are disjoint; no load or store crosses a logical tail.
            unsafe {
                let values = tile_sums::<F32x8, 8>((left, right), (column * rows + row, rows))
                    .map(|value| _mm256_castsi256_ps(value.to_bits()));

                let first = _mm256_unpacklo_ps(values[0], values[1]);
                let second = _mm256_unpackhi_ps(values[0], values[1]);
                let third = _mm256_unpacklo_ps(values[2], values[3]);
                let fourth = _mm256_unpackhi_ps(values[2], values[3]);
                let fifth = _mm256_unpacklo_ps(values[4], values[5]);
                let sixth = _mm256_unpackhi_ps(values[4], values[5]);
                let seventh = _mm256_unpacklo_ps(values[6], values[7]);
                let eighth = _mm256_unpackhi_ps(values[6], values[7]);

                let low = [
                    _mm256_shuffle_ps::<0x44>(first, third),
                    _mm256_shuffle_ps::<0xee>(first, third),
                    _mm256_shuffle_ps::<0x44>(second, fourth),
                    _mm256_shuffle_ps::<0xee>(second, fourth),
                ];
                let high = [
                    _mm256_shuffle_ps::<0x44>(fifth, seventh),
                    _mm256_shuffle_ps::<0xee>(fifth, seventh),
                    _mm256_shuffle_ps::<0x44>(sixth, eighth),
                    _mm256_shuffle_ps::<0xee>(sixth, eighth),
                ];

                for lane in 0..4 {
                    _mm256_storeu_ps(
                        output.add((row + lane) * columns + column),
                        _mm256_permute2f128_ps::<0x20>(low[lane], high[lane]),
                    );
                    _mm256_storeu_ps(
                        output.add((row + lane + 4) * columns + column),
                        _mm256_permute2f128_ps::<0x31>(low[lane], high[lane]),
                    );
                }
            }
        }
    }
}
