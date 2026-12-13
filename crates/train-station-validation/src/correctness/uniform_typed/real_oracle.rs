//! Independent IEEE encoding and stream oracle; no train-station conversions are used.

use train_station::ErrorKind;

use crate::ValidationError;
use crate::contract::RangeKind;
use crate::correctness::arange_typed::Expected;
use crate::correctness::arange_typed::format::Format;
use crate::correctness::uniform_typed::real::RealScenario;

pub(super) fn encode(kind: RangeKind, value: f64) -> u64 {
    let source = Format::of(RangeKind::F64).unwrap();
    if let Some(exact) = source.decode(value.to_bits()) {
        return Format::of(kind).unwrap().round(exact);
    }

    let infinity = match kind {
        RangeKind::F64 => 0x7ff0_0000_0000_0000,
        RangeKind::F16 => 0x7c00,
        RangeKind::Bf16 => 0x7f80,
        _ => unreachable!(),
    };
    let sign = u64::from(value.is_sign_negative()) << (kind.dtype().element_stride() * 8 - 1);
    sign | infinity | u64::from(value.is_nan())
}

pub(super) fn decode(kind: RangeKind, bits: u64) -> f64 {
    match Format::of(kind).unwrap().decode(bits) {
        Some(exact) => f64::from_bits(Format::of(RangeKind::F64).unwrap().round(exact)),
        None => match kind {
            RangeKind::F64 => f64::from_bits(bits),
            RangeKind::F16 => {
                if bits & 0x3ff == 0 {
                    if bits & 0x8000 == 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    f64::NAN
                }
            }
            RangeKind::Bf16 => {
                if bits & 0x7f == 0 {
                    if bits & 0x8000 == 0 {
                        f64::INFINITY
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    f64::NAN
                }
            }
            _ => unreachable!(),
        },
    }
}

pub(super) fn expected(scenario: RealScenario) -> Result<Expected, ValidationError> {
    let [count, seed, counter, first, second, _] = scenario.words.0;
    let first_bits = first as u32;
    let second_bits = second as u32;
    let first = f64::from(f32::from_bits(first_bits));
    let second = f64::from(f32::from_bits(second_bits));
    let uniform = scenario.family == "uniform";
    let random = scenario.family != "linspace";
    let maximum = match scenario.kind {
        RangeKind::F16 => 65_504.0,
        RangeKind::Bf16 => decode(scenario.kind, 0x7f7f),
        _ => f64::MAX,
    };

    if !first.is_finite()
        || !second.is_finite()
        || (random && second < 0.0)
        || (uniform
            && (first.abs() > maximum || (first + second).abs() > maximum || second > maximum))
    {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    let width = scenario.kind.dtype().element_stride();
    if count > u64::MAX / width as u64 {
        return Ok(Expected::Error(ErrorKind::Layout));
    }
    if random && counter.checked_add(count).is_none() {
        return Ok(Expected::Error(ErrorKind::Shape));
    }
    if count > 1 << 20 {
        return Err(ValidationError::setup(
            "real constructor oracle materialization bound",
        ));
    }

    let mut bytes = Vec::with_capacity(count as usize * width);
    for index in 0..count {
        let value = match scenario.family {
            "linspace" => {
                if index == 0 {
                    first
                } else if index == count - 1 {
                    second
                } else {
                    first + (second - first) * (index as f64 / (count - 1) as f64)
                }
            }
            _ if second == 0.0 => first,
            "normal" => {
                first + second * crate::correctness::normal_typed::standard(seed, counter + index)
            }
            _ => {
                let word = super::oracle::stream_word(seed, counter + index);
                let unit = if scenario.kind == RangeKind::F64 {
                    (word >> 11) as f64 / 9_007_199_254_740_992.0
                } else {
                    (word >> 40) as f64 / 16_777_216.0
                };
                first + second * unit
            }
        };

        let mut bits = encode(scenario.kind, value);
        let upper_bound = encode(scenario.kind, first + second);

        if uniform
            && second > 0.0
            && decode(scenario.kind, bits) >= decode(scenario.kind, upper_bound)
        {
            let sign = 1 << (width * 8 - 1);
            let lower = if upper_bound & (sign - 1) == 0 {
                sign | 1
            } else if upper_bound & sign == 0 {
                upper_bound - 1
            } else {
                upper_bound + 1
            };
            bits = if decode(scenario.kind, lower)
                > decode(scenario.kind, encode(scenario.kind, first))
            {
                lower
            } else {
                encode(scenario.kind, first)
            };
        }

        bytes.extend_from_slice(&bits.to_le_bytes()[..width]);
    }

    Ok(Expected::Values {
        count: count as usize,
        bytes,
    })
}
