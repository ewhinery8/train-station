//! Serial strided pair walk. Packed ranks use the vector loop in the parent.

use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::fill_input_strides;

use super::{FusedPair, Ports, SlotReg};

pub(super) fn write_strided<B, R, const LEFT: bool, const RIGHT: bool>(body: B, ports: &Ports<'_>)
where
    B: FusedPair,
    R: SlotReg,
{
    let rank = ports.out_layout.rank();
    let numel = ports.out_layout.numel();
    if numel == 0 {
        return;
    }

    let shape = ports.out_layout.shape();

    if rank <= INLINE_RANK {
        let mut coords = [0usize; INLINE_RANK];
        let mut rows = [[0isize; INLINE_RANK]; 5];
        copy_inline(ports, &mut rows, rank);
        stride_loop::<B, R, LEFT, RIGHT>(
            body,
            ports,
            &mut Cursor {
                coords: &mut coords[..rank],
                shape,
                strides: [
                    &rows[0][..rank],
                    &rows[1][..rank],
                    &rows[2][..rank],
                    &rows[3][..rank],
                    &rows[4][..rank],
                ],
            },
        );
        return;
    }

    let mut coords = vec![0usize; rank];
    let mut rows = vec![0isize; rank * 5];
    copy_heap(ports, &mut rows, rank);
    stride_loop::<B, R, LEFT, RIGHT>(
        body,
        ports,
        &mut Cursor {
            coords: &mut coords,
            shape,
            strides: [
                &rows[..rank],
                &rows[rank..rank * 2],
                &rows[rank * 2..rank * 3],
                &rows[rank * 3..rank * 4],
                &rows[rank * 4..],
            ],
        },
    );
}

fn copy_inline(ports: &Ports<'_>, rows: &mut [[isize; INLINE_RANK]; 5], rank: usize) {
    fill_input_strides(
        ports.seed_layout,
        ports.out_layout.shape(),
        &mut rows[0][..rank],
    );
    fill_input_strides(
        ports.left_layout,
        ports.out_layout.shape(),
        &mut rows[1][..rank],
    );
    fill_input_strides(
        ports.right_layout,
        ports.out_layout.shape(),
        &mut rows[2][..rank],
    );
    let output = ports.out_layout.byte_strides();
    rows[3][..rank].copy_from_slice(&output[..rank]);
    rows[4][..rank].copy_from_slice(&output[..rank]);
}

fn copy_heap(ports: &Ports<'_>, rows: &mut [isize], rank: usize) {
    fill_input_strides(
        ports.seed_layout,
        ports.out_layout.shape(),
        &mut rows[..rank],
    );
    fill_input_strides(
        ports.left_layout,
        ports.out_layout.shape(),
        &mut rows[rank..rank * 2],
    );
    fill_input_strides(
        ports.right_layout,
        ports.out_layout.shape(),
        &mut rows[rank * 2..rank * 3],
    );
    let output = ports.out_layout.byte_strides();
    rows[rank * 3..rank * 4].copy_from_slice(output);
    rows[rank * 4..].copy_from_slice(output);
}

struct Cursor<'a> {
    coords: &'a mut [usize],
    shape: &'a [usize],
    strides: [&'a [isize]; 5],
}

fn stride_loop<B, R, const LEFT: bool, const RIGHT: bool>(
    body: B,
    ports: &Ports<'_>,
    cursor: &mut Cursor<'_>,
) where
    B: FusedPair,
    R: SlotReg,
{
    let mut offsets = [
        ports.seed_layout.byte_offset(),
        ports.left_layout.byte_offset(),
        ports.right_layout.byte_offset(),
        ports.out_layout.byte_offset(),
        ports.out_layout.byte_offset(),
    ];
    let bases = [ports.seed, ports.left, ports.right];
    let numel = ports.out_layout.numel();

    for index in 0..numel {
        // SAFETY: engines pass a one-lane R; broadcast strides address live initialized inputs.
        // Rank 0 alone writes fresh dense outputs, and unrequested pointers are never accessed.
        unsafe {
            let seed = R::load(bases[0].add(offsets[0]).cast());
            let left = R::load(bases[1].add(offsets[1]).cast());
            let right = R::load(bases[2].add(offsets[2]).cast());
            let grads = R::apply::<B, LEFT, RIGHT>(body, seed, left, right);

            if LEFT {
                R::store(grads.0, ports.out_left.add(offsets[3]).cast());
            }
            if RIGHT {
                R::store(grads.1, ports.out_right.add(offsets[4]).cast());
            }
        }

        if index + 1 == numel {
            break;
        }
        advance(cursor, &mut offsets);
    }
}

fn advance(cursor: &mut Cursor<'_>, offsets: &mut [usize; 5]) {
    let Cursor {
        coords,
        shape,
        strides,
    } = cursor;

    for dim in (0..shape.len()).rev() {
        if coords[dim] + 1 < shape[dim] {
            coords[dim] += 1;

            for lane in 0..5 {
                offsets[lane] = offsets[lane].wrapping_add_signed(strides[lane][dim]);
            }
            return;
        }

        for lane in 0..5 {
            offsets[lane] =
                offsets[lane].wrapping_sub((strides[lane][dim] as usize).wrapping_mul(coords[dim]));
        }

        coords[dim] = 0;
    }
}
