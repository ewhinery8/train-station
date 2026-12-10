//! Launch tables for a mapped reduction: each factor placement picks one monomorphized walk.

#![allow(clippy::too_many_arguments)]

use crate::kernel::KernelConfiguration;
use crate::ops::shared::canonical::sum_fast::{DivInputs, WALK_PACKED, WALK_ROW, WALK_SCALAR, run};
use crate::ops::shared::canonical::sum_map::{
    DIV_LEADING, DIV_PACKED, DivRightBody, FactorBody, FactorPlace, LayoutOp, LayoutRight,
    NegateBody, PlaceGeom, SumMapBody, factor_f32, factor_place,
};
use crate::ops::shared::canonical::sum_to::SumWork;
use crate::runtime::TeamGrant;

pub(in crate::ops::shared) fn launch_negate(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    geom: PlaceGeom,
) -> Result<(), crate::error::TensorError> {
    if work.uniform && !work.single {
        // SAFETY: a uniform seed is one aligned f32 at the layout's byte offset.
        let seed = unsafe {
            work.source
                .add(work.layout.byte_offset())
                .cast::<f32>()
                .read()
        };
        let sum = NegateBody.total(super::repeated_sum(seed, work.per_destination));
        return crate::ops::shared::canonical::sum_to::fill_value(grant, configuration, work, sum);
    }

    if geom.row {
        run::<NegateBody, WALK_ROW>(grant, configuration, work, NegateBody)
    } else if geom.packed {
        run::<NegateBody, WALK_PACKED>(grant, configuration, work, NegateBody)
    } else {
        run::<NegateBody, WALK_SCALAR>(grant, configuration, work, NegateBody)
    }
}

pub(in crate::ops::shared) fn launch_factor<const OP: u8>(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    factor: (&crate::layout::Layout, *const u8, PlaceGeom),
) -> Result<(), crate::error::TensorError> {
    let (layout, pointer, geom) = factor;
    let place = factor_place(work.layout, layout, geom);
    let ptr = factor_f32(pointer, layout);
    let inner = work.destination_count;

    macro_rules! launch {
        ($place:ident, $walk:expr) => {
            run::<FactorBody<OP, { FactorPlace::$place.code() }>, $walk>(
                grant,
                configuration,
                work,
                FactorBody::new(ptr, inner),
            )
        };
    }

    match place {
        FactorPlace::RowSame => launch!(RowSame, WALK_ROW),
        FactorPlace::RowInner => launch!(RowInner, WALK_ROW),
        FactorPlace::RowOuter => launch!(RowOuter, WALK_ROW),
        FactorPlace::RowSplat => launch!(RowSplat, WALK_ROW),
        FactorPlace::PackDest => launch!(PackDest, WALK_PACKED),
        FactorPlace::PackShared => launch!(PackShared, WALK_PACKED),
        FactorPlace::PackPerDest => launch!(PackPerDest, WALK_PACKED),
        FactorPlace::PackOne => launch!(PackOne, WALK_PACKED),
        FactorPlace::Slow => run::<LayoutOp<OP>, WALK_SCALAR>(
            grant,
            configuration,
            work,
            LayoutOp::new(layout, pointer),
        ),
    }
}

pub(in crate::ops::shared) fn launch_div_right(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    inputs: DivInputs<'_>,
) -> Result<(), crate::error::TensorError> {
    let left_place = factor_place(work.layout, inputs.left_layout, inputs.geom);
    let right_place = factor_place(work.layout, inputs.right_layout, inputs.geom);
    let left = factor_f32(inputs.left, inputs.left_layout);
    let right = factor_f32(inputs.right, inputs.right_layout);
    let inner = work.destination_count;

    if left_place.is_row() && right_place.is_row() {
        return launch_right_row(
            grant,
            configuration,
            work,
            (left, right, inner, left_place.code(), right_place.code()),
        );
    }

    if left_place.is_packed() && right_place.is_packed() {
        return launch_right_pack(
            grant,
            configuration,
            work,
            (left, right, inner, left_place.code(), right_place.code()),
        );
    }

    run::<LayoutRight, WALK_SCALAR>(
        grant,
        configuration,
        work,
        LayoutRight::new(
            inputs.left_layout,
            inputs.left,
            inputs.right_layout,
            inputs.right,
        ),
    )
}

fn launch_right_row(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    spec: (*const f32, *const f32, usize, u8, u8),
) -> Result<(), crate::error::TensorError> {
    let (left, right, inner, lcode, rcode) = spec;

    macro_rules! launch_right_row_arm {
        ($l:literal, $r:literal) => {
            if lcode == $l && rcode == $r {
                return run::<DivRightBody<DIV_LEADING, $l, $r>, WALK_ROW>(
                    grant,
                    configuration,
                    work,
                    DivRightBody::new(left, right, inner),
                );
            }
        };
    }

    launch_right_row_arm!(0, 0);
    launch_right_row_arm!(0, 1);
    launch_right_row_arm!(0, 2);
    launch_right_row_arm!(0, 3);
    launch_right_row_arm!(1, 0);
    launch_right_row_arm!(1, 1);
    launch_right_row_arm!(1, 2);
    launch_right_row_arm!(1, 3);
    launch_right_row_arm!(2, 0);
    launch_right_row_arm!(2, 1);
    launch_right_row_arm!(2, 2);
    launch_right_row_arm!(2, 3);
    launch_right_row_arm!(3, 0);
    launch_right_row_arm!(3, 1);
    launch_right_row_arm!(3, 2);
    launch_right_row_arm!(3, 3);
    unreachable!("row factor codes are 0..=3")
}

fn launch_right_pack(
    grant: &TeamGrant<'_>,
    configuration: KernelConfiguration,
    work: &SumWork<'_>,
    spec: (*const f32, *const f32, usize, u8, u8),
) -> Result<(), crate::error::TensorError> {
    let (left, right, inner, lcode, rcode) = spec;

    macro_rules! launch_right_pack_arm {
        ($l:literal, $r:literal) => {
            if lcode == $l && rcode == $r {
                return run::<DivRightBody<DIV_PACKED, $l, $r>, WALK_PACKED>(
                    grant,
                    configuration,
                    work,
                    DivRightBody::new(left, right, inner),
                );
            }
        };
    }

    launch_right_pack_arm!(4, 4);
    launch_right_pack_arm!(4, 5);
    launch_right_pack_arm!(4, 6);
    launch_right_pack_arm!(4, 7);
    launch_right_pack_arm!(5, 4);
    launch_right_pack_arm!(5, 5);
    launch_right_pack_arm!(5, 6);
    launch_right_pack_arm!(5, 7);
    launch_right_pack_arm!(6, 4);
    launch_right_pack_arm!(6, 5);
    launch_right_pack_arm!(6, 6);
    launch_right_pack_arm!(6, 7);
    launch_right_pack_arm!(7, 4);
    launch_right_pack_arm!(7, 5);
    launch_right_pack_arm!(7, 6);
    launch_right_pack_arm!(7, 7);
    unreachable!("packed factor codes are 4..=7")
}
