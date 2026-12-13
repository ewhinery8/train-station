use train_station::runtime::CpuFeatures;
use train_station::{BuiltinCpuProvider, Runtime, Tensor};

use super::{Provider, available, store};
use crate::contract::{GraphWords, PreparedPractical};

const PAIRS: [(u32, u32, u32); 9] = [
    (0x8000_0000, 0x8000_0000, 0x8000_0000),
    (0, 0x8000_0000, 0),
    (1, 1, 2),
    (0x7f80_0000, 0xff80_0000, 0xffc0_0000),
    (0xff80_1234, 0x3f80_0000, 0xffc0_1234),
    (0x7fc0_5678, 0xffc0_1234, 0x7fc0_5678),
    (0x3f80_0000, 0x7f80_1234, 0x7fc0_1234),
    (0x3f80_0000, 0x3380_0000, 0x3f80_0000),
    (0x7f7f_ffff, 0x7f7f_ffff, 0x7f80_0000),
];

#[test]
fn streamed_add_and_copy_preserve_special_bits_prefixes_tails_canaries_and_terminal_fence() {
    let left: Vec<_> = (0..41)
        .map(|index| f32::from_bits(PAIRS[index % PAIRS.len()].0))
        .collect();
    let right: Vec<_> = (0..41)
        .map(|index| f32::from_bits(PAIRS[index % PAIRS.len()].1))
        .collect();

    for count in 0..=33 {
        for offset in 0..4 {
            for add in [false, true] {
                let sentinel = f32::from_bits(0x7fa0_1234);
                let mut output = vec![sentinel; count + 8];
                let destination = output.as_mut_ptr().wrapping_add(offset);

                // SAFETY: live sources cover count elements, the output owns count
                // disjoint slots, and store fences before the assertions read it.
                let receipt =
                    unsafe { store(add, (left.as_ptr(), right.as_ptr(), destination), count) };

                assert_eq!(receipt.fenced, receipt.vectors > 0);
                if available() && count >= 7 {
                    assert!(receipt.vectors > 0);
                }

                for (index, value) in output.iter().enumerate() {
                    let expected = if (offset..offset + count).contains(&index) {
                        let pair = PAIRS[(index - offset) % PAIRS.len()];
                        if add { pair.2 } else { pair.0 }
                    } else {
                        sentinel.to_bits()
                    };
                    assert_eq!(
                        value.to_bits(),
                        expected,
                        "count={count} offset={offset} add={add} index={index}"
                    );
                }
            }
        }
    }
}

#[test]
fn unaligned_destination_declines_streaming_and_worker_completion_makes_values_visible() {
    let left = [0.25f32; 17];
    let mut storage = [0xa5u8; 17 * 4 + 8];
    let offset = (1..=4)
        .find(|&offset| !(storage.as_ptr().wrapping_add(offset) as usize).is_multiple_of(4))
        .unwrap();
    let destination = storage.as_mut_ptr().wrapping_add(offset).cast();
    assert!(!(destination as usize).is_multiple_of(4));

    // SAFETY: write_unaligned handles this byte buffer; the output never overlaps the source.
    let receipt = unsafe { store(false, (left.as_ptr(), left.as_ptr(), destination), 17) };

    assert_eq!(receipt.vectors, 0);
    assert!(!receipt.fenced);

    for bytes in storage[offset..offset + 17 * 4].as_chunks::<4>().0 {
        assert_eq!(*bytes, 0.25f32.to_ne_bytes());
    }
    assert!(storage[..offset].iter().all(|&byte| byte == 0xa5));
    assert!(storage[offset + 17 * 4..].iter().all(|&byte| byte == 0xa5));

    let (output, receipt) = std::thread::spawn(|| {
        let input = vec![0.75f32; 8193];
        let mut output = vec![0.0f32; input.len()];
        // SAFETY: the issuing worker exclusively owns output and joins only after store fences.
        let receipt = unsafe {
            store(
                true,
                (input.as_ptr(), input.as_ptr(), output.as_mut_ptr()),
                input.len(),
            )
        };
        (output, receipt)
    })
    .join()
    .unwrap();

    assert!(output.iter().all(|&value| value == 1.5));
    assert_eq!(receipt.fenced, available());
}

fn runtime(streaming: bool, features: CpuFeatures) -> Runtime {
    let builder = Runtime::builder()
        .cpu_features(features)
        .fusion(false)
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap();
    let builder = if streaming {
        builder.install(Provider).unwrap()
    } else {
        builder
    };
    builder.build().unwrap()
}

fn rotating(streaming: bool, (operation, consumer): (u32, u32)) -> (Vec<u32>, Vec<&'static str>) {
    let runtime = runtime(streaming, CpuFeatures::ALL);
    let packet = runtime.enter(|| {
        let inputs: Vec<_> = (0..6)
            .map(|ordinal| {
                Tensor::from_iter(
                    (0..16).map(|index| (index as f32 - 8.0) / 8.0 + ordinal as f32),
                    &[16],
                )
                .unwrap()
            })
            .collect();
        let words = GraphWords::decode(
            &[32, 1, operation, consumer, 16, 6, 1 << 30]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )
        .unwrap();

        let mut owner = PreparedPractical::new(&inputs, &words).unwrap();
        owner.reset().unwrap();
        owner.invoke(true).unwrap();
        owner
            .observe()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    });

    (
        packet,
        runtime
            .selected_paths()
            .iter()
            .map(|path| path.name)
            .collect(),
    )
}

#[test]
fn rotating_three_slot_add_copy_and_immediate_sum_keep_values_and_distinct_selected_paths() {
    for operation in [0, 1] {
        for consumer in [0, 1] {
            let (expected, controls) = rotating(false, (operation, consumer));
            let (actual, trial) = rotating(true, (operation, consumer));

            assert_eq!(actual, expected);
            assert!(!controls.iter().any(|name| name.starts_with("arm_")));

            if available() {
                let selected = if operation == 0 {
                    "arm_add_stream"
                } else {
                    "arm_copy_stream"
                };
                assert!(trial.iter().filter(|&&name| name == selected).count() >= 6);
                if consumer == 1 {
                    assert!(trial.iter().any(|name| name.starts_with("sum")));
                }
            }
        }
    }
}

#[test]
fn streamed_provider_preserves_broadcast_stride_and_disabled_isa_fallbacks() {
    for (features, strided, broadcast) in [
        (CpuFeatures::NONE, false, false),
        (CpuFeatures::ALL, true, false),
        (CpuFeatures::ALL, false, true),
    ] {
        let runtime = runtime(true, features);

        if features == CpuFeatures::NONE {
            assert!(!runtime.cpu_features().sse2());
        }

        runtime.enter(|| {
            let input =
                Tensor::from_iter((0..32).map(|index| index as f32 / 8.0), &[4, 8]).unwrap();
            let input = if strided {
                input.transpose(0, 1).unwrap()
            } else {
                input
            };
            let right = if broadcast {
                Tensor::from_slice(&[0.25f32]).unwrap()
            } else {
                Tensor::from_iter(std::iter::repeat_n(0.25f32, input.numel()), input.shape())
                    .unwrap()
            };
            let output = input.add(&right).unwrap();

            assert_eq!(output.dtype(), &train_station::F32_DTYPE);
            assert_eq!(
                output.to_vec::<f32>().unwrap(),
                input
                    .to_vec::<f32>()
                    .unwrap()
                    .into_iter()
                    .map(|value| value + 0.25f32)
                    .collect::<Vec<_>>()
            );
            assert!(
                !runtime
                    .selected_paths()
                    .iter()
                    .any(|path| path.name == "arm_add_stream")
            );
        });
    }
}

#[test]
fn selected_streaming_teams_publish_complete_tail_values_after_each_issuer_fences() {
    if !available() {
        return;
    }

    let runtime = Runtime::builder()
        .cpu_execution(train_station::runtime::CpuExecutionOptions::new().with_max_workers(4))
        .fusion(false)
        .dispatch_trace_limit(64)
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(Provider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let source =
            Tensor::from_iter((0..65537).map(|index| index as f32 / 8.0), &[65537]).unwrap();
        let output = source.add(&source).unwrap();
        let values = output.to_vec::<f32>().unwrap();

        assert!(
            values
                .iter()
                .enumerate()
                .all(|(index, &value)| value == index as f32 / 4.0)
        );

        let mut target = Tensor::zeros(&[65537]).unwrap();
        target.copy_(&output).unwrap();
        assert_eq!(target.to_vec::<f32>().unwrap(), values);

        let paths = runtime.selected_paths();
        assert!(paths.iter().any(|path| path.name == "arm_add_stream"));
        assert!(paths.iter().any(|path| path.name == "arm_copy_stream"));
    });
}
