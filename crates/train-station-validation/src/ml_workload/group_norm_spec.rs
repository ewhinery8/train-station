//! Group normalization from the examples' mean/biased-variance composition.
use crate::ValidationError;
use crate::ml_workload::layout::{Builder, Group};
use crate::ml_workload::spec::{Cursor, ElementType, InputSpec, OPTIMIZER_SGD};

pub(super) const KIND_GROUP_NORM: u32 = 10;

/// Native-only changes used to verify normalization checker sensitivity.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u32)]
pub enum GroupNormFault {
    None,
    WrongGroups,
    WrongEpsilon,
}

/// Two samples and four channels, trained by momentum SGD.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct GroupNormSpec {
    pub groups: usize,
    pub spatial: usize,
    pub fault: GroupNormFault,
}

impl GroupNormSpec {
    pub(super) fn words(&self) -> (u32, u32, u32, Vec<u32>) {
        (
            KIND_GROUP_NORM,
            OPTIMIZER_SGD,
            0,
            vec![self.groups as u32, self.spatial as u32, self.fault as u32],
        )
    }

    pub(super) fn decode(cursor: &mut Cursor<'_>, flags: u32) -> Result<Self, ValidationError> {
        let groups = cursor.count()?;
        let spatial = cursor.count()?;
        let fault = match cursor.word()? {
            0 => GroupNormFault::None,
            1 => GroupNormFault::WrongGroups,
            2 => GroupNormFault::WrongEpsilon,
            _ => return Err(ValidationError::setup("unknown GroupNorm fault")),
        };

        if flags != 0 || !matches!(groups, 1 | 2 | 4) || !matches!(spatial, 1 | 2) {
            return Err(ValidationError::setup(
                "invalid GroupNorm workload shape or flags",
            ));
        }

        Ok(Self {
            groups,
            spatial,
            fault,
        })
    }

    pub(super) fn input_specs(&self, steps: usize) -> Vec<InputSpec> {
        let input = |shape| InputSpec {
            element: ElementType::F32,
            shape,
        };
        let mut inputs = vec![input(vec![4]), input(vec![4])];

        for _ in 0..steps {
            inputs.extend([
                input(vec![2, 4, self.spatial]),
                input(vec![2, 4, self.spatial]),
            ]);
        }

        inputs
    }

    pub(super) fn layout(&self, builder: &mut Builder) {
        let length = 8 * self.spatial;
        // Group mean/variance, two seeded VJP reductions and the final seeded sum.
        let depth = (3 * 4 * self.spatial / self.groups + length + 4) as u64;

        builder.push(("loss", Group::Loss), (1, depth));
        builder.push(("flags", Group::Flags), (2, 0));

        for name in ["gain", "shift"] {
            builder.push((name, Group::Gradient), (4, depth));
        }
        builder.push(("normalized", Group::Output), (length, depth));
        builder.push(("input", Group::InputGradient), (length, depth));
        // The local VJP before mean/variance projection supplies its cancellation scale.
        builder.push(("input_unprojected", Group::InputGradient), (length, depth));

        for name in ["affine_input", "affine_offset"] {
            builder.push((name, Group::Output), (length, depth));
        }

        for name in ["seeded_affine_input", "seeded_affine_offset"] {
            builder.push((name, Group::Loss), (length, depth));
        }

        for group in [Group::Parameter, Group::Velocity] {
            for name in ["gain", "shift"] {
                builder.push((name, group), (4, depth));
            }
        }
    }
}
