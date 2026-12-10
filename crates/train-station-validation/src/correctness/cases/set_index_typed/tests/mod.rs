use super::{PREFIX, cases, ledger_rows, scenarios};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};

fn half_words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|word| u16::from_le_bytes(*word))
        .collect()
}

#[test]
fn rows_cover_five_dtypes_by_seven_layouts_with_forward_and_vjp_obligations() {
    assert_eq!(scenarios().len(), 5 * 7);
    assert_eq!(ledger_rows().len(), 5 * 7 * 2);
    let cases = cases();
    assert_eq!(cases.len(), 70);
    let mut ids: Vec<_> = cases.iter().map(|case| case.case_id.as_str()).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 70);

    for case in &cases {
        assert!(case.scenario.starts_with(PREFIX));
        assert_eq!(case.family, "set_index");
        assert_eq!(case.obligation_ids.len(), 1);
        case.fixture.encode().unwrap();
    }
}

#[test]
fn special_values_keep_their_bits_and_the_region_is_replaced() {
    let scenario = scenarios()
        .into_iter()
        .find(|scenario| scenario.name == format!("{PREFIX}f16_special"))
        .unwrap();
    let output = scenario.expected_output();

    // [-0, NaN payload, +inf, -inf, NaN payload]: the value supplies positions 1 and 2.
    let words = half_words(output.bytes());
    assert_eq!(words, [0x8000, 0x7d55, 0x7c00, 0xfc00, 0x7d55]);

    let grads = scenario.expected_grads();
    let [GradSlot::Defined(dest), GradSlot::Defined(value)] = grads.as_slice() else {
        panic!("both operands are tracked");
    };

    // The replaced positions receive zero; the value receives the two seeds it fed.
    let dest = half_words(dest.bytes());
    assert_eq!((dest[1], dest[2]), (0, 0));
    assert_ne!(dest[0], 0);
    assert_eq!(value.shape(), [2]);
}

#[test]
fn transposed_destination_gradient_returns_in_base_layout_and_broadcast_sums_exactly() {
    let transposed = scenarios()
        .into_iter()
        .find(|scenario| scenario.name == format!("{PREFIX}f64_transposed"))
        .unwrap();

    let grads = transposed.expected_grads();
    let GradSlot::Defined(dest) = &grads[0] else {
        panic!("destination gradient");
    };
    assert_eq!(dest.shape(), [2, 3]);

    let broadcast = scenarios()
        .into_iter()
        .find(|scenario| scenario.name == format!("{PREFIX}f64_broadcast"))
        .unwrap();
    let seeds = broadcast.seed_values();
    let grads = broadcast.expected_grads();
    let GradSlot::Defined(value) = &grads[1] else {
        panic!("value gradient");
    };

    // Region positions (0,1), (1,1) feed value[0]; (0,2), (1,2) feed value[1].
    let expected: Vec<u8> = [seeds[1].0 + seeds[4].0, seeds[2].0 + seeds[5].0]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
    assert_eq!(value.bytes(), expected);
}

#[test]
fn singleton_negative_zero_seed_is_copied_not_summed() {
    for dtype in ["f64", "f16", "bf16", "c64", "c128"] {
        let scenario = scenarios()
            .into_iter()
            .find(|scenario| scenario.name == format!("{PREFIX}{dtype}_singleton"))
            .unwrap();
        let grads = scenario.expected_grads();
        let [GradSlot::Defined(dest), GradSlot::Defined(value)] = grads.as_slice() else {
            panic!("both operands are tracked");
        };

        let width = width_of_name(dtype);

        // The destination is fully overwritten; the value keeps the seed's negative zero.
        assert!(dest.bytes().iter().all(|&byte| byte == 0), "{dtype}");
        assert_eq!(value.bytes().len(), width);
        let sign_bits = if dtype.starts_with('c') {
            value.bytes()[width / 2 - 1] & 0x80 != 0 && value.bytes()[width - 1] & 0x80 != 0
        } else {
            value.bytes()[width - 1] & 0x80 != 0
        };
        assert!(sign_bits, "{dtype} lost a negative zero");
    }
}

#[test]
fn independent_checkers_reject_shape_value_and_gradient_faults() {
    for scenario in scenarios() {
        let output = scenario.expected_output();
        assert!(judge_outputs(std::slice::from_ref(&output), &output));
        assert!(!judge_outputs(
            &[EncodedTensor::new(vec![9, 9], output.bytes().to_vec())],
            &output
        ));

        let mut fault = output.bytes().to_vec();
        fault[0] ^= 1;
        assert!(!judge_outputs(
            &[EncodedTensor::new(output.shape().to_vec(), fault)],
            &output
        ));

        let grads = scenario.expected_grads();
        assert!(judge_grads(&grads, &grads));
        assert!(!judge_grads(&[GradSlot::Unused, GradSlot::Unused], &grads));

        for slot in 0..2 {
            let GradSlot::Defined(gradient) = &grads[slot] else {
                unreachable!()
            };
            let mut fault = gradient.bytes().to_vec();
            fault[0] ^= 1;
            let mut faulty = grads.clone();
            faulty[slot] = GradSlot::Defined(EncodedTensor::new(gradient.shape().to_vec(), fault));
            assert!(
                !judge_grads(&faulty, &grads),
                "{} slot {slot}",
                scenario.name
            );
        }
    }
}
