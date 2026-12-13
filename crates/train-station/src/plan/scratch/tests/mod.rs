pub(crate) use super::whole;
use super::*;

#[test]
fn preparations_follow_actual_schedule_before_later_source_slots() {
    let requests = [(80, 10, 11), (16, 0, 5), (64, 1, 6)].map(|(bytes, first, last)| Request {
        disposition: RequestDisposition::PrivateScratch,
        bytes,
        alignment: 16,
        first,
        last,
    });

    let plan = ScratchPlan::new(&requests).unwrap();
    assert_eq!(
        plan.placements
            .iter()
            .map(|placement| placement.slot)
            .collect::<Vec<_>>(),
        [1, 0, 1]
    );
}

#[test]
fn mixed_alignment_growth_empty_escape_and_determinism() {
    let requests = [
        Request {
            disposition: RequestDisposition::PrivateScratch,
            bytes: 17,
            alignment: 16,
            first: 0,
            last: 1,
        },
        Request {
            disposition: RequestDisposition::PrivateScratch,
            bytes: 32,
            alignment: 64,
            first: 0,
            last: 2,
        },
        Request {
            disposition: RequestDisposition::PrivateScratch,
            bytes: 32,
            alignment: 16,
            first: 3,
            last: 4,
        },
        Request {
            disposition: RequestDisposition::Empty,
            bytes: 0,
            alignment: 1,
            first: 0,
            last: 0,
        },
        Request {
            disposition: RequestDisposition::Escaping,
            bytes: 32,
            alignment: 4,
            first: 0,
            last: 6,
        },
    ];

    let first = ScratchPlan::new(&requests).unwrap();
    let second = ScratchPlan::new(&requests).unwrap();

    assert_eq!(first.placements, second.placements);
    assert_eq!(first.slots, second.slots);

    // Both old slots are adequate; choose the smaller resulting aligned capacity.
    assert_eq!(first.placements[2].slot, 0);
    assert_eq!(first.slots.len(), 2);
    assert_eq!(first.slots[1].offset % 64, 0);
    assert_eq!(first.placements[3].disposition, RequestDisposition::Empty);
    assert_eq!(
        first.placements[4].disposition,
        RequestDisposition::Escaping
    );

    let pool = crate::memory::Pool::new();
    let empty = ScratchPlan::new(&requests[3..]).unwrap();
    let frame =
        crate::memory::RipTrack::acquire(&empty, &pool, crate::DeviceInstance::HOST_CPU).unwrap();

    // SAFETY: neither value has a scratch address, including the empty frame.
    assert!(unsafe { frame.region(0) }.is_none());
    // SAFETY: escaping values are never frame-addressable.
    assert!(unsafe { frame.region(1) }.is_none());
}

#[test]
fn closed_lifetimes_budget_and_overflow() {
    let requests: Vec<_> = [(48, 0, 1), (64, 1, 2), (32, 2, 3), (48, 3, 4)]
        .into_iter()
        .map(|(bytes, first, last)| Request {
            disposition: RequestDisposition::PrivateScratch,
            bytes,
            alignment: 16,
            first,
            last,
        })
        .collect();

    let plan = ScratchPlan::new(&requests).unwrap();
    assert_eq!(
        plan.placements
            .iter()
            .map(|placement| placement.slot)
            .collect::<Vec<_>>(),
        [0, 1, 0, 1]
    );
    assert_eq!(plan.bytes(), 112);
    assert_eq!(
        ScratchPlan::with_budget(&requests, 0).unwrap().slots.len(),
        4
    );

    let oversized = Request {
        bytes: usize::MAX,
        ..requests[0]
    };
    assert!(ScratchPlan::new(&[oversized, requests[1]]).is_none());
}

#[test]
fn workspace_shares_disjoint_packs_and_separates_touching_or_overlapping_ones() {
    let need = |bytes, first, last| Some(PackNeed { bytes, first, last });

    // Slots 0 and 2 are disjoint; slot 1 is not an input pack; slot 3 touches slot 2.
    let plan =
        ScratchPlan::workspace(&[need(128, 0, 1), None, need(192, 2, 3), need(64, 3, 4)]).unwrap();

    assert_eq!(plan.placements[0].slot, plan.placements[2].slot);
    assert_ne!(plan.placements[3].slot, plan.placements[2].slot);
    assert_eq!(plan.placements[1].disposition, RequestDisposition::Empty);
    assert_eq!(plan.slots.len(), 2);

    // One 192-byte slot plus the 64-byte one, not 128 + 192 + 64.
    assert_eq!(plan.bytes(), 256);
    assert_eq!(plan.alignment(), 64);

    for slot in &*plan.slots {
        assert_eq!(slot.offset % 64, 0);
        assert!(slot.offset + slot.bytes <= plan.bytes());
    }

    // Overlapping intervals are live together and cannot share.
    let overlapping = ScratchPlan::workspace(&[need(128, 0, 2), need(128, 1, 3)]).unwrap();
    assert_eq!(overlapping.slots.len(), 2);
    assert_eq!(overlapping.bytes(), 256);
}

#[test]
fn workspace_declines_an_overflowing_span_and_is_independent_of_input_order() {
    let need = |bytes, first, last| Some(PackNeed { bytes, first, last });
    assert!(ScratchPlan::workspace(&[need(usize::MAX, 0, 0), need(64, 1, 1)]).is_none());

    let forward = ScratchPlan::workspace(&[need(64, 0, 0), need(64, 1, 1)]).unwrap();
    let reversed = ScratchPlan::workspace(&[need(64, 1, 1), need(64, 0, 0)]).unwrap();

    assert_eq!(forward.bytes(), 64);
    assert_eq!(reversed.bytes(), 64);
    assert_eq!(forward.placements[0].slot, forward.placements[1].slot);
    assert_eq!(reversed.placements[0].slot, reversed.placements[1].slot);
}
