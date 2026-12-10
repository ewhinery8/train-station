use super::super::trunc_bytes;
use crate::worker::TimingScope;
use crate::worker::native::{ShapePair, owned_half_inputs, owned_ones_of};

fn meta(dtype: u32, count: u64) -> Vec<u8> {
    [
        dtype.to_le_bytes().to_vec(),
        1u32.to_le_bytes().to_vec(),
        count.to_le_bytes().to_vec(),
    ]
    .concat()
}

#[test]
fn completed_trunc_metadata_counts_actual_fixed_slots_and_rejects_faults() {
    for (dtype, width) in [("f32", 4u64), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        let code = crate::fixture::FixtureDtype::named(dtype).unwrap().code;
        for (tracking, elements) in [(1, 4), (2, 3), (3, 5)] {
            let ticket = crate::worker::TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
                .with_tracking(tracking)
                .with_shape((1, [2, 1, 1]), (1, [1, 1, 1]));
            let pair = ShapePair {
                left: (1, [2, 1, 1]),
                right: (1, [1, 1, 1]),
            };
            let owned = if matches!(dtype, "f16" | "bf16") {
                owned_half_inputs(&pair, (tracking, false), dtype == "bf16").unwrap()
            } else {
                owned_ones_of(&pair, (false, tracking, false), dtype == "f64").unwrap()
            };
            let metadata = vec![
                meta(code, 2),
                if tracking & 1 != 0 {
                    meta(code, 2)
                } else {
                    vec![0; 8]
                },
                if tracking & 2 != 0 {
                    meta(code, 1)
                } else {
                    vec![0; 8]
                },
            ];
            let expected = (&metadata[0][..], &owned, ticket);

            assert_eq!(trunc_bytes(&metadata, expected).unwrap(), elements * width);

            let requested = if tracking & 1 != 0 { 1 } else { 2 };
            let mut faults = Vec::new();
            let mut missing = metadata.clone();
            missing.pop();
            faults.push(missing);
            for wrong in [vec![0; 8], meta(0xffff, 2), meta(code, 99), vec![0; 3]] {
                let mut changed = metadata.clone();
                changed[requested] = wrong;
                faults.push(changed);
            }
            let mut swapped = metadata.clone();
            swapped.swap(1, 2);
            faults.push(swapped);
            let mut output = metadata.clone();
            output[0] = meta(code, 1);
            faults.push(output);
            if tracking != 3 {
                let mut unrequested = metadata.clone();
                unrequested[3 - requested] = meta(code, 1);
                faults.push(unrequested);
            }

            for fault in faults {
                assert!(trunc_bytes(&fault, expected).is_err());
            }
        }
    }
}
