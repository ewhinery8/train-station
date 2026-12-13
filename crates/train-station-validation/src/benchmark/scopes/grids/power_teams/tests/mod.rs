use super::*;

#[test]
fn crossover_schedule_keeps_scope_demand_and_unique_bindings() {
    let items = rows(&[TimingScope::ForwardWarm, TimingScope::ForwardBackward]);
    assert_eq!(items.len(), 24);
    for (index, item) in items.iter().enumerate() {
        assert_eq!(item.rank_a, 1);
        assert_eq!(item.rank_b, 0);
        assert_eq!(item.tracking, 3);
        assert_eq!(item.attributes, 2.5f32.to_le_bytes());
        assert!(
            items[index + 1..]
                .iter()
                .all(|other| { item.case_id != other.case_id || item.scope != other.scope })
        );
    }
    assert!(rows(&[TimingScope::BackwardOnly, TimingScope::ForwardCold]).is_empty());
}
