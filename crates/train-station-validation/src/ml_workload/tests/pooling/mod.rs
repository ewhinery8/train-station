//! The CNN workload's pooling options (max `dilation` and `ceil_mode`, average `ceil_mode` and
//! `divisor_override`) on the candidate: PyTorch's pooled sizes, the pooled maps of the first
//! update against an independent f64 reference, and the refusal to encode what revision 2 of the
//! wire cannot carry.
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_examples::optimizers::SgdSettings;

use super::super::*;
use crate::ml_workload::tests::inputs;

mod reference;

use reference::{assert_close, reference, segment};

fn conv(groups: usize) -> ConvLayer {
    ConvLayer {
        out_channels: 4,
        kernel: 3,
        stride: 1,
        padding: 1,
        dilation: 1,
        groups,
    }
}

/// Shape-preserving convolutions, a residual and two pools with a window of three, step two and
/// a border of one, so every pooled map is a few elements wide and ceil mode changes some size.
fn base() -> CnnSpec {
    let pool = PoolLayer {
        size: 3,
        step: 2,
        border: 1,
    };
    CnnSpec {
        batch: 2,
        input_channels: 2,
        height: 13,
        width: 12,
        conv1: conv(2),
        max_pool: pool,
        conv2: conv(4),
        avg_pool: pool,
        divisor: AverageDivisor::IncludePad,
        max_dilation: 1,
        max_ceil_mode: false,
        avg_ceil_mode: false,
        divisor_override: None,
        residual: true,
        zero_padded_max: false,
        dropped_pooling_option: None,
        outputs: 3,
        settings: SgdSettings {
            learning_rate: 0.1,
            momentum: 0.9,
            nesterov: false,
        },
    }
}

fn workload(cnn: CnnSpec) -> WorkloadSpec {
    WorkloadSpec {
        steps: 3,
        precision: Precision::F32,
        workload: Workload::Cnn(cnn),
    }
}

/// PyTorch's `pooling_output_shape` with the division in floating point.
fn pytorch_length(length: usize, layer: PoolLayer, (dilation, ceil): (usize, bool)) -> usize {
    let extent = dilation * (layer.size - 1) + 1;
    let slack = (length + 2 * layer.border - extent) as f64 / layer.step as f64;
    let windows = if ceil { slack.ceil() } else { slack.floor() } as usize + 1;
    let starts_in_border = (windows - 1) * layer.step >= length + layer.border;
    windows - usize::from(ceil && starts_in_border)
}

#[test]
fn pooled_geometry_follows_the_pytorch_output_size() {
    for (height, width) in [(9, 8), (13, 12), (14, 15), (16, 11)] {
        for (dilation, max_ceil, avg_ceil) in (1..=3).flat_map(|dilation| {
            [(false, false), (true, false), (false, true), (true, true)]
                .map(|(max_ceil, avg_ceil)| (dilation, max_ceil, avg_ceil))
        }) {
            let spec = CnnSpec {
                height,
                width,
                max_dilation: dilation,
                max_ceil_mode: max_ceil,
                avg_ceil_mode: avg_ceil,
                ..base()
            };

            let geometry = spec.geometry().unwrap();
            let pooled = [height, width]
                .map(|length| pytorch_length(length, spec.max_pool, (dilation, max_ceil)));
            let averaged =
                pooled.map(|length| pytorch_length(length, spec.avg_pool, (1, avg_ceil)));

            assert_eq!(
                geometry.pooled, pooled,
                "{height}x{width} {dilation} {max_ceil}"
            );
            assert_eq!(geometry.averaged, averaged, "{height}x{width} {avg_ceil}");
        }
    }

    // A zero dilation or a zero divisor override is not a network.
    for broken in [
        CnnSpec {
            max_dilation: 0,
            ..base()
        },
        CnnSpec {
            divisor_override: Some(0),
            ..base()
        },
    ] {
        assert!(broken.geometry().is_none());
        assert!(pack(&workload(broken.clone()), &inputs(&workload(broken))).is_err());
    }
}

/// Each option with whether it changes the max pooled map (the average options must not).
fn option_specs() -> Vec<(&'static str, bool, CnnSpec)> {
    vec![
        (
            "max dilation",
            true,
            CnnSpec {
                max_dilation: 2,
                ..base()
            },
        ),
        (
            "max ceil",
            true,
            CnnSpec {
                max_ceil_mode: true,
                ..base()
            },
        ),
        (
            "max dilation and ceil",
            true,
            CnnSpec {
                max_dilation: 2,
                max_ceil_mode: true,
                ..base()
            },
        ),
        (
            "average ceil, include pad",
            false,
            CnnSpec {
                avg_ceil_mode: true,
                ..base()
            },
        ),
        (
            "average ceil, exclude pad",
            false,
            CnnSpec {
                avg_ceil_mode: true,
                divisor: AverageDivisor::ExcludePad,
                ..base()
            },
        ),
        (
            "divisor override",
            false,
            CnnSpec {
                divisor_override: Some(5),
                ..base()
            },
        ),
        (
            "negative divisor override with ceil",
            false,
            CnnSpec {
                divisor_override: Some(-3),
                avg_ceil_mode: true,
                ..base()
            },
        ),
        (
            "every option",
            true,
            CnnSpec {
                max_dilation: 2,
                max_ceil_mode: true,
                avg_ceil_mode: true,
                divisor: AverageDivisor::ExcludePad,
                ..base()
            },
        ),
    ]
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn every_pooling_option_reaches_the_pooled_maps_of_the_first_update() {
    let plain = workload(base());
    let plain_values = pack(&plain, &inputs(&plain)).unwrap();
    let plain_max = segment(&plain, &plain_values, "pool_max");
    let plain_avg = segment(&plain, &plain_values, "pool_avg");
    let Workload::Cnn(plain_cnn) = &plain.workload else {
        unreachable!()
    };

    let data = inputs(&plain);
    let (maxed, averaged) = reference(plain_cnn, &data, &plain_max);
    assert_close(&plain_max, &maxed, "default max");
    assert_close(&plain_avg, &averaged, "default average");

    for (name, changes_max, cnn) in option_specs() {
        let spec = workload(cnn.clone());
        let data = inputs(&spec);
        let values = pack(&spec, &data).unwrap();

        assert_eq!(values.len(), spec.pack_len(), "{name}");
        assert!(values.iter().all(|value| value.is_finite()), "{name}");
        assert_eq!(bits(&values), bits(&pack(&spec, &data).unwrap()), "{name}");

        let max_values = segment(&spec, &values, "pool_max");
        let avg_values = segment(&spec, &values, "pool_avg");
        let (maxed, averaged) = reference(&cnn, &data, &max_values);

        assert_close(&max_values, &maxed, &format!("{name}: max"));
        assert_close(&avg_values, &averaged, &format!("{name}: average"));
        assert_eq!(bits(&max_values) != bits(&plain_max), changes_max, "{name}");
        assert_ne!(
            bits(&avg_values),
            bits(&plain_avg),
            "{name}: silently dropped"
        );
    }
}

fn decoded(words: &[u32]) -> Result<Request, ValidationError> {
    GraphWords::decode(&words_to_bytes(words)).and_then(|words| Request::decode(&words))
}

#[test]
fn pooling_options_round_trip_through_wire_revision_3() {
    // The default spec is the revision 2 words under the new revision plus six default words.
    let plain = workload(base());
    let words = plain.to_words().unwrap();
    assert_eq!((words[0], words[1], words.len()), (OPCODE, ABI, 39));
    assert_eq!(&words[33..], &[1, 0, 0, 0, 0, 0]);
    assert_eq!(
        decoded(&words).unwrap(),
        Request::Run(Box::new(plain.clone()))
    );

    for (name, _, cnn) in option_specs() {
        let spec = workload(cnn);
        let words = spec.to_words().unwrap();

        assert_eq!(words.len(), 39, "{name}");
        assert_ne!(
            (&words[33..], words[6]),
            (&plain.to_words().unwrap()[33..], 0),
            "{name}: the options are on the wire"
        );
        assert_eq!(
            decoded(&words).unwrap(),
            Request::Run(Box::new(spec)),
            "{name}"
        );
    }

    // Hand-written words: dilation 3, max ceil, average ceil, override -7 as low and high words.
    let spec = workload(CnnSpec {
        max_dilation: 3,
        max_ceil_mode: true,
        avg_ceil_mode: true,
        divisor_override: Some(-7),
        ..base()
    });
    assert_eq!(
        &spec.to_words().unwrap()[33..],
        &[3, 1, 1, 1, 0xffff_fff9, 0xffff_ffff]
    );

    // The full `i64` range survives; zero does not describe a network.
    for value in [i64::MIN, i64::MAX, 1 << 40, -1] {
        let spec = workload(CnnSpec {
            divisor_override: Some(value),
            ..base()
        });
        let Ok(Request::Run(back)) = decoded(&spec.to_words().unwrap()) else {
            panic!("{value} did not decode");
        };
        assert_eq!(*back, spec, "{value}");
    }

    let zero = workload(CnnSpec {
        divisor_override: Some(0),
        ..base()
    });
    assert!(decoded(&zero.to_words().unwrap()).is_err());
}

#[test]
fn malformed_pooling_option_words_are_rejected() {
    let good = workload(CnnSpec {
        max_ceil_mode: true,
        divisor_override: Some(5),
        ..base()
    })
    .to_words()
    .unwrap();
    assert!(decoded(&good).is_ok());
    let cut = good.len();

    // A switch that is neither 0 nor 1, a dilation of zero, a truncated option block and
    // trailing words.
    for (index, value) in [(34, 2), (35, 7), (36, 2), (33, 0)] {
        let mut bad = good.clone();
        bad[index] = value;
        assert!(decoded(&bad).is_err(), "word {index} = {value}");
    }

    // An absent override that carries a value is not canonical.
    let mut absent = good.clone();
    absent[36] = 0;
    assert!(decoded(&absent).is_err());

    for keep in [cut - 1, cut - 6, 33] {
        assert!(decoded(&good[..keep]).is_err(), "cut to {keep} words");
    }

    let mut long = good.clone();
    long.push(0);
    assert!(decoded(&long).is_err());
}

#[test]
fn a_stale_wire_revision_is_refused_both_ways() {
    // A revision 2 spec or ping is not answered by this build, and a revision 3 ping is
    // not a revision 2 ping: the native shim answers the revision it was built for, so a stale
    // shim fails the ping check of the harness.
    let mut old = workload(base()).to_words().unwrap();
    old[1] = ABI - 1;
    assert!(decoded(&old).is_err());

    let mut ping = ping_words();
    assert_eq!(ping, [OPCODE, ABI, 0]);
    ping[1] = ABI - 1;
    assert!(decoded(&ping).is_err());

    assert_eq!(
        super::super::apply(
            &GraphWords::decode(&words_to_bytes(&ping_words())).unwrap(),
            &[]
        )
        .unwrap()
        .to_vec::<f32>()
        .unwrap(),
        vec![ABI as f32]
    );
}

#[test]
fn a_dropped_pooling_option_is_a_reference_only_flag() {
    use crate::ml_workload::DroppedPoolingOption::{
        AverageCeilMode, DivisorOverride, MaxCeilMode, MaxDilation,
    };

    let mut flags = Vec::new();
    for dropped in [MaxCeilMode, MaxDilation, AverageCeilMode, DivisorOverride] {
        let spec = workload(CnnSpec {
            dropped_pooling_option: Some(dropped),
            ..base()
        });
        let words = spec.to_words().unwrap();
        // The base spec is residual (8192); only the drop bit is compared.
        let flag = words[6] & !8192;
        assert!(!flags.contains(&flag), "{dropped:?} has its own flag");
        flags.push(flag);

        assert_eq!(
            decoded(&words).unwrap(),
            Request::Run(Box::new(spec.clone()))
        );

        // The candidate has no way to drop an option, so it refuses rather than agree.
        assert!(Session::new(&spec, &inputs(&spec)).is_err(), "{dropped:?}");
    }

    assert_eq!(flags, [32768, 65536, 131072, 262144]);

    // Two dropped options at once and a flag outside the mask are malformed.
    let mut both = workload(base()).to_words().unwrap();
    both[6] = 32768 | 65536;
    assert!(decoded(&both).is_err());
    let mut outside = workload(base()).to_words().unwrap();
    outside[6] = 524288;
    assert!(decoded(&outside).is_err());
}
