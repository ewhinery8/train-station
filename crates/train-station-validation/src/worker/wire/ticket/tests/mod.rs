#[test]
fn timing_tracking_mask_is_bounded_for_stateful_recipe_inputs() {
    let ticket =
        super::TimingTicket::new(super::TimingScope::ForwardBackward, 1, 1).with_tracking(255);

    for index in 0..8 {
        assert!(ticket.tracks(index));
    }

    for index in [8, 9, 12, 64, usize::MAX] {
        assert!(!ticket.tracks(index));
    }

    for bit in 0..8 {
        let ticket = ticket.with_tracking(1 << bit);
        for index in 0..8 {
            assert_eq!(ticket.tracks(index), index == bit);
        }
    }
}
