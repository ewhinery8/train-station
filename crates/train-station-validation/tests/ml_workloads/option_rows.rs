//! The pooling-option rows of the CNN workload: max pool dilation and
//! `ceil_mode`, average pool `ceil_mode` with both divisors, and `divisor_override`, each beside
//! a wide invariance row that carries every option. Seeds, budgets and the a priori constant are
//! the CNN kind's, fixed before any candidate observation.
use train_station_examples::layers::pooling::AverageDivisor;
use train_station_validation::ml_workload::{CnnSpec, PoolLayer, Workload};

use super::rows::{Row, cnn_wide, conv_layer, network_row, rows, sgd_network};

/// Shape-preserving grouped convolutions with a residual and pools of window three, step two and
/// border one, so the pooling options change the pooled extents. The input is 16 by 12 (see the
/// hand counts in the tests below).
fn cnn_options() -> CnnSpec {
    let pool = PoolLayer {
        size: 3,
        step: 2,
        border: 1,
    };
    CnnSpec {
        batch: 2,
        input_channels: 4,
        height: 16,
        width: 12,
        conv1: conv_layer(4, (3, 1, 1), 2),
        max_pool: pool,
        conv2: conv_layer(4, (3, 1, 1), 4),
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
        settings: sgd_network(false),
    }
}

/// The wide invariance network with every pooling option on, so the pooled paths of the
/// four-worker comparison carry dilation, both ceil modes and a negative divisor override.
fn cnn_wide_options() -> CnnSpec {
    CnnSpec {
        max_pool: PoolLayer {
            size: 3,
            step: 2,
            border: 1,
        },
        avg_pool: PoolLayer {
            size: 3,
            step: 2,
            border: 1,
        },
        max_dilation: 2,
        max_ceil_mode: true,
        avg_ceil_mode: true,
        divisor_override: Some(-5),
        ..cnn_wide()
    }
}

/// Every pooling-option row, the wide invariance row last.
pub fn option_rows() -> Vec<Row> {
    let mut wide = network_row(
        "cnn_wide_options_invariance",
        Workload::Cnn(cnn_wide_options()),
    );
    wide.invariance_only = true;

    vec![
        network_row(
            "cnn_max_dilation_ceil",
            Workload::Cnn(CnnSpec {
                max_dilation: 2,
                max_ceil_mode: true,
                ..cnn_options()
            }),
        ),
        network_row(
            "cnn_avg_ceil_include",
            Workload::Cnn(CnnSpec {
                avg_ceil_mode: true,
                ..cnn_options()
            }),
        ),
        network_row(
            "cnn_avg_ceil_exclude",
            Workload::Cnn(CnnSpec {
                avg_ceil_mode: true,
                divisor: AverageDivisor::ExcludePad,
                ..cnn_options()
            }),
        ),
        network_row(
            "cnn_divisor_override",
            Workload::Cnn(CnnSpec {
                avg_ceil_mode: true,
                divisor_override: Some(5),
                ..cnn_options()
            }),
        ),
        network_row(
            "cnn_options_combined",
            Workload::Cnn(CnnSpec {
                max_dilation: 2,
                max_ceil_mode: true,
                avg_ceil_mode: true,
                divisor: AverageDivisor::ExcludePad,
                divisor_override: Some(-4),
                ..cnn_options()
            }),
        ),
        wide,
    ]
}

/// Length of one named segment of the first update.
fn segment_len(row: &str, name: &str) -> usize {
    let row = rows().into_iter().find(|item| item.name == row).unwrap();
    row.spec
        .layout()
        .iter()
        .find(|segment| segment.step == 0 && segment.name == name)
        .unwrap()
        .len
}

/// PyTorch's pooled sizes of the option rows counted by hand. Every pool has window 3, stride 2 and
/// border 1 on a padded axis (`n + 2`); the conv layers keep 16 by 12, and a map has
/// `batch * channels = 8` planes.
///
/// - Max pool, dilation 1, floor: height `(18 - 3) / 2 + 1 = 8`, width `(14 - 3) / 2 + 1 = 6`,
///   so 48 values per plane, 384 in all.
/// - Max pool, dilation 2 (reach 5), ceil: height `ceil((18 - 5) / 2) + 1 = 8`, width
///   `ceil((14 - 5) / 2) + 1 = 6` (the last window starts at 14 and 10, inside the map), so the
///   same 8 by 6 as dilation 1 with floor: ceil and dilation cancel here, which only the
///   reference-only plants can tell apart (7 by 5 without ceil, 9 by 7 without dilation).
/// - Average pool on 8 by 6, floor: height `(10 - 3) / 2 + 1 = 4`, width `(8 - 3) / 2 + 1 = 3`,
///   so 12 per plane, 96 in all; ceil: height `ceil(7 / 2) + 1 = 5` (the last window starts at
///   8, inside the 8 rows plus the border), width `ceil(5 / 2) + 1 = 4`, so 20 per plane, 160.
#[test]
fn the_option_rows_have_the_pooled_sizes_counted_by_hand() {
    for (row, pooled, averaged) in [
        ("cnn_max_dilation_ceil", 384, 96),
        ("cnn_avg_ceil_include", 384, 160),
        ("cnn_avg_ceil_exclude", 384, 160),
        ("cnn_divisor_override", 384, 160),
        ("cnn_options_combined", 384, 160),
    ] {
        assert_eq!(segment_len(row, "pool_max"), pooled, "{row} max pool");
        assert_eq!(segment_len(row, "pool_avg"), averaged, "{row} average pool");
    }
}

#[test]
fn the_option_rows_pin_the_options_they_name() {
    let cnn = |name: &str| match rows()
        .into_iter()
        .find(|item| item.name == name)
        .unwrap()
        .spec
        .workload
    {
        Workload::Cnn(cnn) => cnn,
        _ => unreachable!("a CNN row"),
    };

    let dilation = cnn("cnn_max_dilation_ceil");
    assert_eq!((dilation.max_dilation, dilation.max_ceil_mode), (2, true));
    assert!(!dilation.avg_ceil_mode && dilation.divisor_override.is_none());

    let include = cnn("cnn_avg_ceil_include");
    let exclude = cnn("cnn_avg_ceil_exclude");
    assert!(include.avg_ceil_mode && exclude.avg_ceil_mode);
    assert_eq!(
        (include.divisor, exclude.divisor),
        (AverageDivisor::IncludePad, AverageDivisor::ExcludePad)
    );
    assert_eq!(cnn("cnn_divisor_override").divisor_override, Some(5));

    let combined = cnn("cnn_options_combined");
    assert_eq!(combined.divisor_override, Some(-4));
    assert!(combined.max_ceil_mode && combined.avg_ceil_mode && combined.max_dilation == 2);
}
