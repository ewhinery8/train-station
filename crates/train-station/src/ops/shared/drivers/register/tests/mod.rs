use super::PrioritySlot;
use crate::kernel::DEFAULT_KERNEL_PRIORITY;
use crate::ops::shared::simd::Isa;

const LANES: [Option<Isa>; 4] = [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)];
const SLOTS: [PrioritySlot; 3] = [PrioritySlot::F32, PrioritySlot::F64, PrioritySlot::Integral];

#[test]
fn float_priorities_are_the_ones_before_the_integral_band() {
    assert_eq!(PrioritySlot::F32.priority(None), DEFAULT_KERNEL_PRIORITY);
    assert_eq!(
        PrioritySlot::F64.priority(None),
        DEFAULT_KERNEL_PRIORITY - 1
    );

    for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
        assert_eq!(PrioritySlot::F32.priority(Some(isa)), isa.priority());
        assert_eq!(PrioritySlot::F64.priority(Some(isa)), isa.priority() + 1);
    }
}

#[test]
fn integral_bands_sit_two_steps_off_the_float_bands() {
    assert_eq!(
        PrioritySlot::Integral.priority(None),
        DEFAULT_KERNEL_PRIORITY - 2
    );
    assert_eq!(
        PrioritySlot::Integral.priority(Some(Isa::Avx2)),
        Isa::Avx2.priority() + 2
    );
}

#[test]
fn no_two_lanes_of_one_operation_share_a_priority() {
    let mut seen = Vec::new();
    for slot in SLOTS {
        for isa in LANES {
            let priority = slot.priority(isa);
            assert!(
                !seen.contains(&priority),
                "{slot:?} {isa:?} repeats {priority}"
            );
            seen.push(priority);
        }
    }
}
