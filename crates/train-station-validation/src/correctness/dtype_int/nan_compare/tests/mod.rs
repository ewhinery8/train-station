use super::Floats;
use crate::correctness::oracle::int_cast_f16::HalfTarget;

fn floats(target: HalfTarget) -> Floats {
    Floats {
        format: target.format(),
        complex: target.is_complex(),
    }
}

/// The payload-sensitive fault: plain byte equality.
fn bytewise(_: Floats, ours: &[u8], theirs: &[u8]) -> bool {
    ours == theirs
}

/// An element is excused when either component is NaN on both sides (whole-element rule).
fn whole_element(floats: Floats, ours: &[u8], theirs: &[u8]) -> bool {
    let any_nan = |element: &[u8]| {
        element
            .chunks_exact(floats.component_width())
            .any(|part| floats.is_nan(part))
    };
    ours == theirs || (any_nan(ours) && any_nan(theirs))
}

type Rule = fn(Floats, &[u8], &[u8]) -> bool;

fn honest(floats: Floats, ours: &[u8], theirs: &[u8]) -> bool {
    floats.element_agrees(ours, theirs)
}

/// The pairs (ours, theirs) a correct comparison accepts: a NaN of another sign or payload.
fn accepted(target: HalfTarget) -> Vec<(Vec<u8>, Vec<u8>)> {
    [(0x7E00u16, 0xFE01u16), (0x7C01, 0xFFFF)]
        .into_iter()
        .map(|(ours_bits, theirs_bits)| {
            (
                target.convert(&ours_bits.to_le_bytes()),
                target.convert(&theirs_bits.to_le_bytes()),
            )
        })
        .collect()
}

/// The pairs a correct comparison refuses: a different number, a signed zero, a NaN against
/// a number, and for a complex element a different imaginary part beside a NaN real part.
fn refused(target: HalfTarget) -> Vec<(Vec<u8>, Vec<u8>)> {
    let of = |bits: u16| target.convert(&bits.to_le_bytes());
    let mut out = vec![
        (of(0x3C00), of(0x4000)),
        (of(0x0000), of(0x8000)),
        (of(0x7E00), of(0x3C00)),
        (of(0x7C00), of(0x7E00)),
    ];
    if target.is_complex() {
        let width = target.component_width();
        let mut other = of(0x7E00);
        other[width] = 1;
        out.push((of(0x7E00), other));
    }

    out
}

fn rejects(rule: Rule, target: HalfTarget) -> bool {
    let floats = floats(target);
    accepted(target)
        .iter()
        .any(|(ours, theirs)| !rule(floats, ours, theirs))
        || refused(target)
            .iter()
            .any(|(ours, theirs)| rule(floats, ours, theirs))
}

#[test]
fn a_nan_agrees_with_any_nan_in_every_float_and_complex_format() {
    for target in HalfTarget::ALL {
        let floats = floats(target);
        assert_eq!(floats.width(), target.width());

        for (ours, theirs) in accepted(target) {
            assert_ne!(ours, theirs, "{}", target.name());
            assert!(floats.element_agrees(&ours, &theirs), "{}", target.name());
        }

        for (ours, theirs) in refused(target) {
            assert!(!floats.element_agrees(&ours, &theirs), "{}", target.name());
        }
    }
}

#[test]
fn the_first_disagreeing_element_is_named_by_index() {
    for target in HalfTarget::ALL {
        let floats = floats(target);
        let of = |bits: u16| target.convert(&bits.to_le_bytes());
        let ours = [of(0x3C00), of(0x7E00), of(0x4000)].concat();
        let same = [of(0x3C00), of(0xFE01), of(0x4000)].concat();
        let off = [of(0x3C00), of(0x7E00), of(0x4400)].concat();

        assert_eq!(floats.first_disagreement(&ours, &same), None);
        assert_eq!(floats.first_disagreement(&ours, &off), Some(2));
        assert_eq!(
            floats.first_disagreement(&ours, &ours[..ours.len() - floats.width()]),
            Some(2)
        );
    }
}

#[test]
fn planted_comparison_faults_are_rejected_and_the_control_is_not() {
    for target in HalfTarget::ALL {
        assert!(!rejects(honest, target), "{}", target.name());
        assert!(rejects(bytewise, target), "{}", target.name());
    }

    // The whole-element rule is wrong only where an element holds two floats.
    for target in HalfTarget::ALL {
        assert_eq!(rejects(whole_element, target), target.is_complex());
    }
}
