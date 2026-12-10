//! The CNN workload specifications: the padded and dilated row, the dense row and the wide row.

use train_station_examples::layers::pooling::AverageDivisor;
use train_station_validation::ml_workload::{CnnSpec, ConvLayer, PoolLayer};

use super::sgd_network;

/// Dilation one; `(kernel, stride, padding)`.
pub fn conv_layer(
    out_channels: usize,
    (kernel, stride, padding): (usize, usize, usize),
    groups: usize,
) -> ConvLayer {
    ConvLayer {
        out_channels,
        kernel,
        stride,
        padding,
        dilation: 1,
        groups,
    }
}

/// Two convolutions (grouped with stride, padding and dilation 2, then depthwise), a padded max
/// pool, a padded average pool and a global mean: every border and divisor case at once.
pub fn cnn(divisor: AverageDivisor) -> CnnSpec {
    CnnSpec {
        batch: 2,
        input_channels: 4,
        height: 12,
        width: 11,
        conv1: ConvLayer {
            dilation: 2,
            ..conv_layer(4, (3, 2, 1), 2)
        },
        max_pool: PoolLayer {
            size: 3,
            step: 2,
            border: 1,
        },
        conv2: conv_layer(4, (3, 1, 1), 4),
        avg_pool: PoolLayer {
            size: 2,
            step: 1,
            border: 1,
        },
        divisor,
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

/// A dense network: valid first convolution, a padded second one, unpadded max pool and an
/// exclude-pad average pool with a stride of two, trained with Nesterov momentum.
pub(super) fn cnn_dense() -> CnnSpec {
    CnnSpec {
        batch: 3,
        input_channels: 3,
        height: 10,
        width: 9,
        conv1: conv_layer(6, (3, 1, 0), 1),
        max_pool: PoolLayer {
            size: 2,
            step: 2,
            border: 0,
        },
        conv2: conv_layer(6, (2, 1, 1), 1),
        avg_pool: PoolLayer {
            size: 3,
            step: 2,
            border: 1,
        },
        divisor: AverageDivisor::ExcludePad,
        max_dilation: 1,
        max_ceil_mode: false,
        avg_ceil_mode: false,
        divisor_override: None,
        residual: false,
        zero_padded_max: false,
        dropped_pooling_option: None,
        outputs: 3,
        settings: sgd_network(true),
    }
}

pub fn cnn_wide() -> CnnSpec {
    CnnSpec {
        batch: 8,
        input_channels: 8,
        height: 32,
        width: 32,
        conv1: conv_layer(16, (3, 1, 1), 1),
        max_pool: PoolLayer {
            size: 2,
            step: 2,
            border: 0,
        },
        conv2: conv_layer(16, (3, 1, 1), 1),
        avg_pool: PoolLayer {
            size: 2,
            step: 2,
            border: 0,
        },
        divisor: AverageDivisor::IncludePad,
        max_dilation: 1,
        max_ceil_mode: false,
        avg_ceil_mode: false,
        divisor_override: None,
        residual: true,
        zero_padded_max: false,
        dropped_pooling_option: None,
        outputs: 4,
        settings: sgd_network(false),
    }
}
