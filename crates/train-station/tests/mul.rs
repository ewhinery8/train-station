#![cfg(feature = "cuda")]
//! Real-device Mul acceptance against an independent bit rule and the CPU composition.
//! Run serially.
mod fused_support;
use fused_support::{DEFAULT_NAN, Op, QUIET, SPECIALS, bits, on, rule, triples};
use train_station::cuda::CudaProvider;
use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuThreading};
use train_station::{BackwardOptions, BuiltinCpuProvider, ErrorKind, F64_DTYPE, Runtime, Tensor};

const LABEL: &str = "mul-acceptance";
/// Registered kernel names for the context: scalar, then four-lane vector; both are `1.0.0`.
const SCALAR: &str = "cuda";
const VECTOR: &str = "cuda-vector";

fn runtime(mode: DispatchMode) -> (Runtime, train_station::DeviceInstance) {
    let mut builder = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_mode(mode)
        .install(BuiltinCpuProvider)
        .unwrap();

    let provider = CudaProvider::try_new(0, LABEL).unwrap();
    let device = provider.install_device(&mut builder).unwrap();

    (builder.build().unwrap(), device)
}

#[test]
fn special_value_products_and_chains_follow_the_bit_rule_in_every_selection_and_tail() {
    let columns = triples();
    let total = columns[0].len();
    assert_eq!(total, 14 * 14 * 14);
    let mut checked = 0usize;
    for (mode, vector) in [
        (DispatchMode::automatic(), None),
        (DispatchMode::force(SCALAR, "1.0.0"), Some(false)),
        (DispatchMode::force(VECTOR, "1.0.0"), Some(true)),
    ] {
        let (runtime, device) = runtime(mode);
        runtime.enter(|| {
            let takes = (1..=70usize).chain([255, 256, 257, 1000, total - 3, total - 1, total]);
            for take in takes {
                let [x, y, z] = [0, 1, 2].map(|column| on(&device, &columns[column][..take]));
                let product = x.mul(&y).and_then(|output| {
                    output.eval()?;
                    Ok(output)
                });

                // The vector function exists only for at least four lanes.
                if vector == Some(true) && take < 4 {
                    let error = product.expect_err("forced vector kernel is ineligible");
                    assert_eq!(error.kind(), ErrorKind::Catalog, "{error}");
                    continue;
                }

                let product = product.unwrap();
                let want_product: Vec<u32> = (0..take)
                    .map(|i| rule(Op::Mul, columns[0][i], columns[1][i]))
                    .collect();
                assert_eq!(bits(&product, &runtime), want_product, "take {take}");

                let chain = product.mul(&z).unwrap();
                let want_chain: Vec<u32> = want_product
                    .iter()
                    .zip(&columns[2])
                    .map(|(&product, &factor)| rule(Op::Mul, product, factor))
                    .collect();
                assert_eq!(bits(&chain, &runtime), want_chain, "chain take {take}");

                checked += 1;
            }
        });
    }

    // 77 takes under automatic and scalar, 74 under vector (1, 2 and 3 are ineligible).
    assert_eq!(checked, 77 + 77 + 74);
}

#[test]
fn offset_views_select_the_vector_function_only_when_sixteen_byte_aligned() {
    let raw: Vec<u32> = (0..300u32)
        .map(|i| SPECIALS[(i as usize * 5) % 14] ^ (i % 3))
        .collect();
    let expect = |from: usize, to: usize| -> Vec<u32> {
        (from..to).map(|i| rule(Op::Mul, raw[i], raw[i])).collect()
    };

    for (mode, aligned_only) in [
        (DispatchMode::automatic(), false),
        (DispatchMode::force(SCALAR, "1.0.0"), false),
        (DispatchMode::force(VECTOR, "1.0.0"), true),
    ] {
        let (runtime, device) = runtime(mode);
        runtime.enter(|| {
            let base = on(&device, &raw);

            for (start, aligned) in [
                (0usize, true),
                (1, false),
                (2, false),
                (3, false),
                (4, true),
            ] {
                let view = base.narrow(0, start as i64, 299 - start).unwrap();
                let result = view.mul(&view).and_then(|out| {
                    out.eval()?;
                    Ok(out)
                });

                if aligned_only && !aligned {
                    assert!(
                        result.is_err(),
                        "offset {start} must not take the vector kernel"
                    );
                } else {
                    assert_eq!(
                        bits(&result.unwrap(), &runtime),
                        expect(start, 299),
                        "offset {start}"
                    );
                }
            }
        });
    }
}

fn seed_bits(count: usize, salt: usize) -> Vec<u32> {
    (0..count)
        .map(|i| match (i + salt) % 9 {
            0 => 0x3e80_0000,
            1 => 0xbfc0_0000,
            2 => 0x8000_0000,
            3 => 0x4000_0000,
            4 => 0x7f80_0000,
            5 => 0xff80_0000,
            6 => 0xffc1_2345,
            7 => 0x0000_0001,
            _ => 0x3f80_0000,
        })
        .collect()
}

#[test]
fn seeded_gradients_equal_the_cpu_composition_bit_for_bit() {
    let (runtime, device) = runtime(DispatchMode::automatic());
    runtime.enter(|| {
        for count in [1usize, 3, 4, 5, 257, 1023, 1024, 1025, 4097] {
            let (first, second, third) = (
                seed_bits(count, 0),
                seed_bits(count, 4),
                seed_bits(count, 7),
            );

            let host = |raw: &[u32]| {
                Tensor::from_iter(raw.iter().map(|&value| f32::from_bits(value)), &[count])
                    .unwrap()
                    .requires_grad(true)
                    .unwrap()
            };

            let (left_cpu, right_cpu) = (host(&first), host(&second));
            let expected = left_cpu.mul(&right_cpu).unwrap();
            let seed_cpu =
                Tensor::from_iter(third.iter().map(|&value| f32::from_bits(value)), &[count])
                    .unwrap();

            expected
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(seed_cpu)
                        .with_retain(false),
                )
                .unwrap();

            let left = on(&device, &first).requires_grad(true).unwrap();
            let right = on(&device, &second).requires_grad(true).unwrap();
            let actual = left.mul(&right).unwrap();

            assert_eq!(
                bits(&actual, &runtime),
                expected
                    .host_read::<f32>()
                    .unwrap()
                    .as_ref()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "forward {count}"
            );

            actual
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(on(&device, &third))
                        .with_retain(false),
                )
                .unwrap();

            // Independent analytic derivative: d(x*y)/dx = y and d(x*y)/dy = x, each scaled by
            // the seed through the same bit rule (never the CPU implementation).
            let analytic = |factor: &[u32]| -> Vec<u32> {
                third
                    .iter()
                    .zip(factor)
                    .map(|(&seed, &other)| rule(Op::Mul, seed, other))
                    .collect()
            };

            assert_eq!(
                bits(&left.grad().unwrap(), &runtime),
                analytic(&second),
                "left analytic {count}"
            );
            assert_eq!(
                bits(&right.grad().unwrap(), &runtime),
                analytic(&first),
                "right analytic {count}"
            );

            for (device_grad, cpu_grad, name) in [
                (left.grad().unwrap(), left_cpu.grad().unwrap(), "left"),
                (right.grad().unwrap(), right_cpu.grad().unwrap(), "right"),
            ] {
                assert_eq!(
                    bits(&device_grad, &runtime),
                    cpu_grad
                        .host_read::<f32>()
                        .unwrap()
                        .as_ref()
                        .iter()
                        .map(|value| value.to_bits())
                        .collect::<Vec<_>>(),
                    "{name} gradient {count}"
                );
            }
        }

        // One tensor on both edges accumulates two device products through device Add.
        let raw = seed_bits(33, 1);
        let tracked = on(&device, &raw).requires_grad(true).unwrap();
        tracked
            .mul(&tracked)
            .unwrap()
            .backward_with(
                BackwardOptions::new()
                    .with_seed(on(&device, &[0x3f80_0000; 33]))
                    .with_retain(false),
            )
            .unwrap();

        let want: Vec<u32> = raw
            .iter()
            .map(|&x| {
                let term = rule(Op::Mul, 0x3f80_0000, x);
                let sum = f32::from_bits(term) + f32::from_bits(term);
                if !sum.is_nan() {
                    sum.to_bits()
                } else if f32::from_bits(term).is_nan() {
                    term | QUIET
                } else {
                    DEFAULT_NAN
                }
            })
            .collect();

        assert_eq!(bits(&tracked.grad().unwrap(), &runtime), want);
    });
}

#[test]
fn unsupported_domains_report_documented_kinds() {
    let (runtime, device) = runtime(DispatchMode::automatic());
    runtime.enter(|| {
        let wide = Tensor::ones(&[2, 3]).unwrap().to_device(&device).unwrap();
        let narrow = Tensor::ones(&[1, 3]).unwrap().to_device(&device).unwrap();

        // Broadcast.
        let error = wide
            .mul(&narrow)
            .and_then(|out| out.eval().map(|_| ()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Device, "{error}");
        assert!(
            error.message().contains("operation mul@1.0.0")
                && error.message().contains(device.context()),
            "{error}"
        );

        // Non-contiguous.
        let strided = Tensor::ones(&[3, 5]).unwrap().to_device(&device).unwrap();
        let strided = strided.transpose(0, 1).unwrap();
        let error = strided
            .mul(&strided)
            .and_then(|out| out.eval().map(|_| ()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Device, "{error}");
        assert!(error.message().contains("operation mul@1.0.0"), "{error}");

        // F64.
        let double = Tensor::from_iter([1.0f64, 2.0], &[2]).unwrap();
        assert_eq!(double.dtype().identity(), F64_DTYPE.identity());
        let double = double.to_device(&device).unwrap();
        let error = double
            .mul(&double)
            .and_then(|out| out.eval().map(|_| ()))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Device, "{error}");
        assert!(error.message().contains("mul"), "{error}");

        // Mixed host/device contexts.
        let host = Tensor::ones(&[2, 3]).unwrap();
        let host = host.to_device(runtime.cpu_device().unwrap()).unwrap();
        assert_eq!(wide.mul(&host).err().unwrap().kind(), ErrorKind::Device);

        // Supported equal-shape work still runs after the rejections.
        assert_eq!(
            bits(&wide.mul(&wide).unwrap(), &runtime),
            vec![0x3f80_0000; 6]
        );
    });
}
