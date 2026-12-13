use super::super::floor_bytes;
use crate::worker::TimingScope;
use crate::worker::native::{ShapePair, owned_half_inputs, owned_ones_of};

fn meta(dtype: u32, shape: &[u64]) -> Vec<u8> {
    let mut bytes = [dtype.to_le_bytes(), (shape.len() as u32).to_le_bytes()].concat();
    for dimension in shape {
        bytes.extend(dimension.to_le_bytes());
    }
    bytes
}

#[test]
fn completed_floor_bytes_come_from_exported_slots_and_reject_faults() {
    for (dtype, width) in [("f32", 4u64), ("f64", 8), ("f16", 2), ("bf16", 2)] {
        let code = crate::fixture::FixtureDtype::named(dtype).unwrap().code;
        let other = crate::fixture::FixtureDtype::named(if dtype == "f32" { "f64" } else { "f32" })
            .unwrap()
            .code;
        for (tracking, elements) in [(1u8, 6u64), (2, 4), (3, 7)] {
            let ticket = crate::worker::TimingTicket::new(TimingScope::ForwardBackward, 1, 1)
                .with_tracking(tracking)
                .with_shape((1, [3, 1, 1]), (1, [1, 1, 1]));
            let pair = ShapePair {
                left: (1, [3, 1, 1]),
                right: (1, [1, 1, 1]),
            };
            let owned = if matches!(dtype, "f16" | "bf16") {
                owned_half_inputs(&pair, (tracking, false), dtype == "bf16").unwrap()
            } else {
                owned_ones_of(&pair, (false, tracking, false), dtype == "f64").unwrap()
            };

            let output = meta(code, &[3]);
            let mut metadata = vec![output.clone()];
            if tracking & 1 != 0 {
                metadata.push(meta(code, &[3]));
            }
            if tracking & 2 != 0 {
                metadata.push(meta(code, &[1]));
            }

            let expected = (&output[..], &owned, ticket);
            assert_eq!(floor_bytes(&metadata, expected).unwrap(), elements * width);

            let mut faults = Vec::new();
            let mut absent = metadata.clone();
            absent.pop();
            faults.push(absent);
            let mut extra = metadata.clone();
            extra.push(meta(code, &[1]));
            faults.push(extra);

            for slot in 1..metadata.len() {
                for wrong in [
                    vec![0; 8],
                    meta(0xffff, &[3]),
                    meta(other, &[3]),
                    meta(code, &[9]),
                ] {
                    let mut changed = metadata.clone();
                    changed[slot] = wrong;
                    faults.push(changed);
                }
            }

            if tracking == 3 {
                let mut swapped = metadata.clone();
                swapped.swap(1, 2);
                faults.push(swapped);
            }

            let mut wrong_output = metadata.clone();
            wrong_output[0] = meta(code, &[2]);
            faults.push(wrong_output);

            for fault in faults {
                assert!(floor_bytes(&fault, expected).is_err());
            }
        }
    }
}
