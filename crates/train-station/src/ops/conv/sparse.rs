//! Nonfinite input adjoints retain the selected ISA and mask absent edges.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::kernels::pack::{Cursor, output_coordinates};
use super::kernels::{gemm::Pointer, gemm::direct, pack::Task};
use crate::ops::shared::simd::Isa;

pub(super) fn execute(isa: Isa, task: Task<'_>, owner: (Pointer, usize, usize)) {
    match isa {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Isa::Avx2 => ranked::<8>(task, owner, avx2),
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        Isa::Avx512 => ranked::<16>(task, owner, avx512),
        _ => direct(task, owner.0, (owner.1, owner.2)),
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
type Update<const L: usize> = unsafe fn((&[f32; L], f32), &mut [f32; L], u16);

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn ranked<const L: usize>(
    task: Task<'_>,
    (out, rank, workers): (Pointer, usize, usize),
    update: Update<L>,
) {
    let (rows, columns, klen) = task.dimensions();
    let blocks = rows.div_ceil(L);
    for job in (rank..task.geometry.groups * blocks).step_by(workers) {
        let group = job / blocks;
        let m0 = job % blocks * L;
        let lanes = (rows - m0).min(L);
        let positions: [_; L] =
            std::array::from_fn(|lane| Cursor::new(m0 + lane, task.row_shape()).index);

        for column in 0..columns {
            let mut acc = [0f32; L];
            let mut k = Cursor::new(0, task.k_shape());

            for _ in 0..klen {
                let right = task.right_value(group, (k.index, column));
                let mut values = [0f32; L];
                let mut mask = 0u16;

                for (lane, &position) in positions[..lanes].iter().enumerate() {
                    if let Some(point) = task.input_point(group, (position, k.index)) {
                        values[lane] = task.left.read(point);
                        mask |= 1 << lane;
                    } else if right.is_finite() {
                        // Keep the ordinary finite-weight chain's literal zero.
                        mask |= 1 << lane;
                    }
                }

                // SAFETY: execute is reached under the admitted ISA guard; both
                // arrays cover all L lanes, and inactive lanes retain their acc.
                unsafe { update((&values, right), &mut acc, mask) };
                k.advance();
            }

            for (lane, &value) in acc[..lanes].iter().enumerate() {
                let (base, stride) =
                    output_coordinates((task.geometry, task.kind), group, m0 + lane);
                // SAFETY: ranks own disjoint row blocks and write each logical
                // channel once; all accesses stay in the inferred NCHW layout.
                unsafe { out.0.add(base + column * stride).cast::<f32>().write(value) };
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;

/// # Safety
/// The host supports AVX2 and FMA.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2((values, right): (&[f32; 8], f32), acc: &mut [f32; 8], mask: u16) {
    let lanes: [i32; 8] = std::array::from_fn(|lane| if mask & (1 << lane) != 0 { -1 } else { 0 });
    // SAFETY: execute admits AVX2+FMA; all unaligned loads/stores cover eight
    // initialized lanes. Clear masked multipliers before FMA to avoid 0*Inf.
    unsafe {
        let mask = arch::_mm256_castsi256_ps(arch::_mm256_loadu_si256(lanes.as_ptr().cast()));
        let old = arch::_mm256_loadu_ps(acc.as_ptr());
        let value = arch::_mm256_fmadd_ps(
            arch::_mm256_loadu_ps(values.as_ptr()),
            arch::_mm256_and_ps(arch::_mm256_set1_ps(right), mask),
            old,
        );
        arch::_mm256_storeu_ps(acc.as_mut_ptr(), arch::_mm256_blendv_ps(old, value, mask));
    }
}

/// # Safety
/// The host supports AVX-512F.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn avx512((values, right): (&[f32; 16], f32), acc: &mut [f32; 16], mask: u16) {
    // SAFETY: execute admits AVX-512+FMA; arrays cover all sixteen lanes.
    // Mask3 preserves the old accumulator and suppresses absent products.
    unsafe {
        let value = arch::_mm512_mask3_fmadd_ps(
            arch::_mm512_loadu_ps(values.as_ptr()),
            arch::_mm512_set1_ps(right),
            arch::_mm512_loadu_ps(acc.as_ptr()),
            mask,
        );
        arch::_mm512_storeu_ps(acc.as_mut_ptr(), value);
    }
}
