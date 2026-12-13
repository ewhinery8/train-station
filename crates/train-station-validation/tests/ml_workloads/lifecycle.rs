//! The frozen candidate-only leaf lifecycle timing panel.

use train_station_validation::worker::{CaseRequest, TimingScope};

use crate::common::leaf_lifecycle;

fn panel() -> Vec<(String, CaseRequest)> {
    use TimingScope::{ForwardCold, ForwardWarm};

    let rows = [
        ("warm", 1, 0, 0, 1, ForwardWarm),
        ("warm", 17, 0, 0, 4, ForwardWarm),
        ("warm", 65537, 0, 0, 1, ForwardWarm),
        ("warm", 65537, 1, 0, 4, ForwardWarm),
        ("warm", 65537, 2, 0, 1, ForwardWarm),
        ("unwind", 17, 3, 0, 1, ForwardWarm),
        ("unwind", 17, 4, 0, 4, ForwardWarm),
        ("refusal", 17, 5, 0, 1, ForwardWarm),
        ("refusal", 17, 6, 0, 4, ForwardWarm),
        ("refusal", 17, 7, 0, 1, ForwardWarm),
        ("absent", 17, 1, 1, 1, ForwardWarm),
        ("zero", 17, 1, 2, 4, ForwardWarm),
        ("reset", 17, 1, 3, 1, ForwardWarm),
        ("empty", 0, 0, 0, 1, ForwardWarm),
        ("cold", 17, 0, 0, 1, ForwardCold),
        ("cold", 65537, 1, 0, 4, ForwardCold),
        ("cold", 17, 2, 0, 1, ForwardCold),
        ("churn-small", 17, 1, 0, 1, ForwardWarm),
        ("churn-large", 65537, 1, 0, 4, ForwardWarm),
        ("churn-small", 17, 1, 0, 4, ForwardWarm),
        ("churn-large", 65537, 1, 0, 1, ForwardWarm),
    ];

    rows.into_iter()
        .map(|(phase, length, mode, state, workers, scope)| {
            let request = leaf_lifecycle::timed(
                &leaf_lifecycle::request(length, mode, state),
                scope,
                workers,
            );
            (
                format!("{phase}-{}-workers{workers}", request.case_id()),
                request,
            )
        })
        .collect()
}

#[test]
fn lifecycle_frozen_panel_keeps_literal_inputs_and_exact_states() {
    let panel = panel();
    assert_eq!(panel.len(), 21);

    for (_, request) in panel {
        let fixture = train_station_validation::Fixture::decode(request.fixture()).unwrap();
        let length = fixture.bases()[0].shape()[0];

        for (input, base) in fixture.bases().iter().enumerate() {
            assert_eq!(
                base.bytes(),
                leaf_lifecycle::bytes(&leaf_lifecycle::values(length, input))
            );
        }

        let words: Vec<_> = request
            .attributes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(
            leaf_lifecycle::expected(length, words[1], words[2]).len(),
            (6 * length + 7) * 4
        );
    }
}
