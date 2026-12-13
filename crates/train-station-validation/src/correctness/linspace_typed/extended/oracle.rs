//! Exact rational fixtures, independent of the constructor's two-sided floating calculation.

use train_station::ErrorKind;

use crate::ValidationError;
use crate::contract::RangeKind;
use crate::correctness::arange_typed::Expected;
use crate::correctness::arange_typed::format::Format;
use crate::correctness::linspace_typed::extended::Scenario;

pub(super) fn expected(scenario: Scenario) -> Result<Expected, ValidationError> {
    let count = scenario.words.0[0];
    let start = f64::from(f32::from_bits(scenario.words.0[3] as u32));
    let end = f64::from(f32::from_bits(scenario.words.0[4] as u32));

    if !start.is_finite() || !end.is_finite() {
        return Ok(Expected::Error(ErrorKind::Shape));
    }

    if count > 131_073 {
        return Err(ValidationError::setup(
            "extended linspace oracle materialization bound",
        ));
    }

    let count = count as usize;
    let bytes = if matches!(scenario.dtype.name, "c64" | "c128") {
        let kind = if scenario.dtype.name == "c64" {
            RangeKind::F32
        } else {
            RangeKind::F64
        };
        let format = Format::of(kind).unwrap();
        let wide = Format::of(RangeKind::F64).unwrap();
        let mut bytes = Vec::with_capacity(count * scenario.dtype.width);

        for index in 0..count {
            // Shipped endpoints/counts are dyadic, so this rational value is exact in F64.
            let value = if index == 0 {
                start
            } else {
                start + (end - start) * index as f64 / (count - 1) as f64
            };
            let bits = if value == 0.0 {
                u64::from(value.is_sign_negative()) << (scenario.dtype.width * 4 - 1)
            } else {
                format.round(wide.decode(value.to_bits()).unwrap())
            };
            let component = scenario.dtype.width / 2;
            bytes.extend(&bits.to_le_bytes()[..component]);
            bytes.extend(std::iter::repeat_n(0, component));
        }
        bytes
    } else {
        let bits = scenario.dtype.width * 8;
        let (lower, upper) = if scenario.dtype.name == "u8" {
            (0.0, 256.0)
        } else {
            let magnitude = (1u64 << (bits - 1)) as f64;
            (-magnitude, magnitude)
        };

        if [start, end]
            .into_iter()
            .take(count.min(2))
            .any(|endpoint| endpoint < lower || endpoint >= upper)
        {
            return Ok(Expected::Error(ErrorKind::Shape));
        }

        let start = start as i128;
        let end = if count > 1 { end as i128 } else { start };
        let denominator = count.saturating_sub(1).max(1) as i128;

        (0..count)
            .flat_map(|index| {
                let numerator = start * denominator + (end - start) * index as i128;
                let value = numerator / denominator;
                value.to_le_bytes()[..scenario.dtype.width].to_vec()
            })
            .collect()
    };

    Ok(Expected::Values { count, bytes })
}
