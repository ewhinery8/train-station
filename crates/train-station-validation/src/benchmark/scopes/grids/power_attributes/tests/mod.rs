use super::*;

#[test]
fn general_scalar_attribute_grid_freezes_domains_budgets_and_backward_scope() {
    let items = rows(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward]);
    assert_eq!(items.len(), 28);
    assert_eq!(items.iter().filter(|item| item.workers == 0).count(), 4);
    let backward: Vec<_> = items
        .iter()
        .filter(|item| item.scope == TimingScope::ForwardBackward)
        .collect();
    assert_eq!(backward.len(), 4);
    for item in backward {
        assert_eq!(item.dims_a, [65537, 1, 1]);
        assert!(matches!(
            item.pattern,
            TimingPattern::PowVaried | TimingPattern::Repeated
        ));
        assert_eq!(item.workers, 1);
        assert!(
            [
                1.25f32.to_le_bytes(),
                (-2.25f32).to_le_bytes(),
                4.0f32.to_le_bytes()
            ]
            .contains(&item.attributes.try_into().unwrap())
        );
    }
    for (index, item) in items.iter().enumerate() {
        assert!(
            items[index + 1..]
                .iter()
                .all(|other| { item.case_id != other.case_id || item.scope != other.scope })
        );
    }
    assert!(rows(&[TimingScope::BackwardOnly]).is_empty());
    for bits in [
        0x4b80_0000u32,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0123,
        0x3fbf_ffff,
        0x3fc0_0001,
    ] {
        let matching: Vec<_> = items
            .iter()
            .filter(|item| item.attributes == bits.to_le_bytes())
            .collect();
        assert!(matching.iter().any(|item| item.dims_a == [65537, 1, 1]));
        assert!(
            matching
                .iter()
                .all(|item| item.scope == TimingScope::ForwardWarm)
        );
    }
}
