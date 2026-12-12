//! Entry boundaries for single-root and transactional multi-root backward.
use std::rc::Rc;

use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::backhaul::{AirBrake, Backhaul, check_leaf};
use crate::gradtrack::graph::TrackRef;
use crate::gradtrack::sparse::sum_existing;
use crate::gradtrack::{BackwardOptions, dark_territory};
use crate::runtime::{DeviceLabel, Runtime};
use crate::tensor::Tensor;

pub(crate) fn run(output: &Tensor, options: BackwardOptions) -> Result<(), TensorError> {
    let runtime = Runtime::clone(output.value().runtime());
    runtime.enter(|| dark_territory(|| run_inner(output, options)))
}

fn run_inner(output: &Tensor, options: BackwardOptions) -> Result<(), TensorError> {
    let runtime = output.value().runtime();
    let _air_brake = AirBrake::engage(runtime)?;
    let seed = prepare_seed(output, options.seed.as_ref())?;

    match output.track() {
        None => {
            return Err(TensorError::new(
                ErrorKind::Gradient,
                "backward requires a tracked tensor",
            ));
        }
        Some(TrackRef::Leaf { slot, generation }) => {
            check_leaf(slot, *generation)?;
            output.eval()?;
            seed.eval()?;
            let value = sum_existing(slot, Rc::clone(seed.value()))?;
            check_leaf(slot, *generation)?;
            slot.publish(value);
        }
        Some(track @ TrackRef::Node { node, .. }) => {
            if node.consumed() {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    "graph history has already been consumed",
                ));
            }

            let mut pass = Backhaul::discover(&[track], options.retain, false)?;
            #[cfg(any(test, feature = "validation"))]
            pass.nodes.index_if_enabled(&mut pass.order);

            output.eval()?;
            pass.deposit(track, seed)?;
            pass.apply()?;
            pass.commit()?;
        }
    }

    Ok(())
}

pub(super) fn prepare_seed(output: &Tensor, seed: Option<&Tensor>) -> Result<Tensor, TensorError> {
    if !(output.dtype().caps().real_float || (seed.is_some() && output.dtype().caps().complex)) {
        return Err(TensorError::new(
            ErrorKind::Gradient,
            format!(
                "backward(): output shape {:?}, dtype {}; ordinary backward requires a real floating tensor (complex outputs require an explicit seed)",
                output.shape(),
                output.dtype().name()
            ),
        ));
    }

    match seed {
        None => {
            if output.rank() != 0 {
                return Err(TensorError::new(
                    ErrorKind::Gradient,
                    format!(
                        "backward(): output shape {:?}, dtype {}; backward without an explicit seed requires a real rank-0 tensor",
                        output.shape(),
                        output.dtype().name()
                    ),
                ));
            }

            crate::gradtrack::backhaul::dtype::unit_seed(output)
        }
        Some(seed) => {
            if !output.value().runtime().same_owner(seed.value().runtime()) {
                return Err(TensorError::new(
                    ErrorKind::Execution,
                    format!(
                        "backward(): seed shape {:?}, dtype {} and output shape {:?}, dtype {} use different runtime owners; seed and output must share one runtime",
                        seed.shape(),
                        seed.dtype().name(),
                        output.shape(),
                        output.dtype().name()
                    ),
                ));
            }

            if seed.shape() != output.shape() {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    format!(
                        "backward(): seed shape {:?} does not match output shape {:?}; shapes must match",
                        seed.shape(),
                        output.shape()
                    ),
                ));
            }

            if seed.dtype().identity() != output.dtype().identity() {
                return Err(TensorError::new(
                    ErrorKind::Dtype,
                    format!(
                        "backward(): seed dtype {} does not match output dtype {}; dtypes must match",
                        seed.dtype().name(),
                        output.dtype().name()
                    ),
                ));
            }

            if seed.device().identity() != output.device().identity() {
                let devices = [seed.device().identity(), output.device().identity()];
                return Err(TensorError::new(
                    ErrorKind::Device,
                    format!(
                        "backward(): seed device {} does not match output device {}; devices must match",
                        DeviceLabel::new(devices[0], &devices),
                        DeviceLabel::new(devices[1], &devices)
                    ),
                ));
            }

            Ok(seed.detach())
        }
    }
}

/// Roots are captured ready values; the merge boundary proved each imported or
/// typed-zero seed's shape, dtype, device and owner. Generations/history remain
/// live facts checked by discovery and publication.
pub(crate) fn run_many(runtime: &Runtime, roots: Vec<(Tensor, Tensor)>) -> Result<(), TensorError> {
    runtime.enter(|| {
        dark_territory(|| {
            let _air_brake = AirBrake::engage(runtime)?;

            for (_, seed) in &roots {
                seed.eval()?;
            }

            let tracks: Vec<_> = roots
                .iter()
                .map(|(output, _)| output.track().expect("captured track"))
                .collect();

            let mut pass = Backhaul::discover(&tracks, false, true)?;
            #[cfg(any(test, feature = "validation"))]
            pass.nodes.index_if_enabled(&mut pass.order);

            for ((_, seed), track) in roots.iter().zip(tracks) {
                pass.deposit(track, seed.detach())?;
            }

            pass.apply()?;
            pass.commit()
        })
    })
}
