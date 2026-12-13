//! Packed panels of one contraction: right panels shared by the team, left panels per rank.

use super::gemm::{Rows, Run, Tile};
use super::pack::{Cursor, Kind, LeftPanel, Panel};
use crate::TensorError;
use crate::kernel::KernelCall;

/// F32 elements from which the whole team packs a right panel.
const TEAM_PACK: usize = 1 << 16;

impl Run<'_> {
    /// Packs the right `panel` before any rank reads it; reports a nonfinite input-adjoint
    /// weight.
    pub(super) fn pack_shared(
        &self,
        call: &KernelCall<'_>,
        (panel, workers): (Tile, usize),
    ) -> Result<bool, TensorError> {
        #[cfg(feature = "validation")]
        if self.native_packing {
            return Ok(self.pack_b_terms(panel));
        }

        let elements = panel.klen * panel.nlen;
        if workers > 1 && elements >= TEAM_PACK {
            call.run_ranked(workers, |rank| self.pack_b(panel, (rank, workers)))?;
        } else {
            self.pack_b(panel, (0, 1));
        }

        // SAFETY: the packers initialized the klen*nlen prefix and no rank is live.
        let packed =
            unsafe { std::slice::from_raw_parts(self.packed_right.0.cast::<f32>(), elements) };
        Ok(self.task.kind == Kind::Input && !packed.iter().all(|value| value.is_finite()))
    }

    /// Packs share `rank` of `parts` of the panel's K terms in every column micro-panel.
    fn pack_b(&self, panel: Tile, (rank, parts): (usize, usize)) {
        let Tile {
            group,
            n0,
            nlen,
            k0,
            klen,
        } = panel;
        let first = klen * rank / parts;
        let last = klen * (rank + 1) / parts;
        let packed = self.packed_right.0.cast::<f32>();

        for column in (0..nlen).step_by(self.nr) {
            let lanes = (nlen - column).min(self.nr);
            let micro = Panel {
                dest: packed.wrapping_add(column * klen + first * lanes),
                first: n0 + column,
                lanes,
                k0: k0 + first,
                klen: last - first,
            };
            // SAFETY: shares split each micro-panel's lanes*klen slots by K term, and the
            // columns and terms are logical for this group.
            unsafe { self.task.pack_right(group, micro) };
        }
    }

    /// Term-major packing through the raw-bit native gather, with the element fallback.
    #[cfg(feature = "validation")]
    fn pack_b_terms(&self, panel: Tile) -> bool {
        let Tile {
            group,
            n0,
            nlen,
            k0,
            klen,
        } = panel;

        let mut cursor = 0;
        let mut exceptional_input = false;

        for column in (0..nlen).step_by(self.nr) {
            let nr = (nlen - column).min(self.nr);
            let mut k = Cursor::new(k0, self.task.k_shape());
            for _ in 0..klen {
                // SAFETY: this B micro-panel owns nr initialized-or-vacant
                // slots and the logical forward weight window is admitted.
                let copied = unsafe {
                    self.task.pack_native_right(
                        (group, k.index),
                        (
                            n0 + column,
                            nr,
                            self.packed_right.0.cast::<f32>().add(cursor),
                        ),
                    )
                };
                if copied {
                    cursor += nr;
                    k.advance();
                    continue;
                }
                for lane in 0..nr {
                    let value = self.task.right_value(group, (k.index, n0 + column + lane));
                    exceptional_input |= self.task.kind == Kind::Input && !value.is_finite();
                    // SAFETY: each micro-panel writes its initialized klen*nr prefix.
                    unsafe {
                        self.packed_right.0.cast::<f32>().add(cursor).write(value);
                    }
                    cursor += 1;
                }
                k.advance();
            }
        }

        exceptional_input
    }

    /// Packs `rows` of the left matrix over the tile's K block into the rank's panel.
    #[inline]
    pub(super) fn pack_a(&self, tile: Tile, rows: Rows) -> *mut f32 {
        let Tile {
            group, k0, klen, ..
        } = tile;
        let Rows { rank, m0, mlen, .. } = rows;
        let packed_left = self
            .packed_left
            .0
            .cast::<f32>()
            .wrapping_add(rank * self.mc * self.kc);

        #[cfg(feature = "validation")]
        let lanes = self.nchw_runs || self.task.packs_channel_runs();
        #[cfg(not(feature = "validation"))]
        let lanes = self.task.packs_channel_runs();

        for row in (0..mlen).step_by(self.mr) {
            let mr = (mlen - row).min(self.mr);
            if !lanes {
                let panel = Panel {
                    dest: packed_left.wrapping_add(row * klen),
                    first: m0 + row,
                    lanes: mr,
                    k0,
                    klen,
                };
                // SAFETY: this rank owns the micro-panel's mr*klen slots; its rows and K
                // terms are logical for this group.
                unsafe { self.task.pack_left(group, panel) };
                continue;
            }

            let mut position = Cursor::new(m0 + row, self.task.row_shape());
            for lane in 0..mr {
                // SAFETY: this rank owns the micro-panel; the lane's K slots
                // are distinct and cover exactly klen logical terms.
                let packed = unsafe {
                    let panel = LeftPanel {
                        dest: packed_left.wrapping_add(row * klen + lane),
                        k0,
                        klen,
                        rows: mr,
                    };
                    #[cfg(feature = "validation")]
                    let packed =
                        self.nchw_runs && self.task.pack_nchw_runs((group, position.index), panel);
                    #[cfg(not(feature = "validation"))]
                    let packed = false;
                    packed || self.task.pack_channels_last((group, position.index), panel)
                };
                if !packed {
                    let mut k = Cursor::new(k0, self.task.k_shape());
                    for term in 0..klen {
                        let value = self.task.left_value(group, (position.index, k.index));
                        // SAFETY: rank owns mc*kc elements; panels contain logical K only.
                        unsafe {
                            packed_left.add(row * klen + term * mr + lane).write(value);
                        }
                        k.advance();
                    }
                }
                position.advance();
            }
        }

        packed_left
    }
}
