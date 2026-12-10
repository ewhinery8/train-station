use super::{PublicationRole, PublicationSlot, validate};
use crate::worker::EncodedTensor;

#[test]
fn publication_table_rejects_wrong_width_shape_order_missing_payload_and_absent_output() {
    let value = EncodedTensor::new(vec![2], 1.0f64.to_le_bytes().repeat(2));
    let output = PublicationSlot::new(
        (0, PublicationRole::Output, 0),
        (4, vec![2], "cpu".to_string()),
        Some(0),
    );
    let absent = PublicationSlot::new(
        (0, PublicationRole::InputGradient, 0),
        (4, vec![2], "cpu".to_string()),
        None,
    );

    validate(
        &[output.clone(), absent.clone()],
        std::slice::from_ref(&value),
    )
    .unwrap();

    for fault in [
        PublicationSlot::new(
            (0, PublicationRole::Output, 0),
            (1, vec![2], "cpu".to_string()),
            Some(0),
        ),
        PublicationSlot::new(
            (0, PublicationRole::Output, 0),
            (4, vec![1], "cpu".to_string()),
            Some(0),
        ),
        PublicationSlot::new(
            (0, PublicationRole::Output, 0),
            (4, vec![2], "cpu".to_string()),
            Some(1),
        ),
        PublicationSlot::new(
            (0, PublicationRole::Output, 0),
            (4, vec![2], "cpu".to_string()),
            None,
        ),
        PublicationSlot::new(
            (0, PublicationRole::Output, 0),
            (4, vec![u64::MAX, 2], "cpu".to_string()),
            Some(0),
        ),
    ] {
        assert!(validate(&[fault], std::slice::from_ref(&value)).is_err());
    }

    assert!(validate(&[absent, output.clone()], std::slice::from_ref(&value)).is_err());
    assert!(validate(&[output.clone(), output], &[value.clone(), value]).is_err());
    assert!(validate(&[], &[EncodedTensor::new(vec![0], vec![])]).is_err());
}
