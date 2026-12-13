//! Order and numerical depth of the values one workload run packs into its single output.
//!
//! Both workers emit this order; the test splits both packs with the same table. A pure
//! function of the spec: no worker computes it for the other.
use crate::ml_workload::spec::{ClassSpec, MlpOptimizer, MlpSpec, Scope, Workload, WorkloadSpec};

/// Stages of rounding outside the contractions and reductions counted in a depth (bias add,
/// activation, scaling, accumulation): a declared constant, not a measurement.
pub const ELEMENTWISE_STAGES: u64 = 4;

/// Kind of values a segment holds. A group shares one scale for its tolerance.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Group {
    Loss,
    /// 1 when the parameter had a gradient, 0 when it was absent. Compared exactly.
    Flags,
    Gradient,
    Output,
    InputGradient,
    Parameter,
    FirstMoment,
    SecondMoment,
    SecondMomentMax,
    Velocity,
    /// Intermediate activations (pooled maps, pooled features, attention output).
    Activation,
    /// Forward output of the trailing evaluation (inference) pass.
    EvalOutput,
    RunningMean,
    RunningVariance,
    /// Optimizer step count of a parameter. Compared exactly.
    Count,
}

impl Group {
    /// Returns whether the group is compared exactly instead of within a tolerance.
    #[inline]
    pub const fn is_exact(self) -> bool {
        matches!(self, Self::Flags | Self::Count)
    }

    /// Returns the name the group carries in the packed output table.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Loss => "loss",
            Self::Flags => "flags",
            Self::Gradient => "gradient",
            Self::Output => "output",
            Self::InputGradient => "input_gradient",
            Self::Parameter => "parameter",
            Self::FirstMoment => "first_moment",
            Self::SecondMoment => "second_moment",
            Self::SecondMomentMax => "second_moment_max",
            Self::Velocity => "velocity",
            Self::Activation => "activation",
            Self::EvalOutput => "eval_output",
            Self::RunningMean => "running_mean",
            Self::RunningVariance => "running_variance",
            Self::Count => "count",
        }
    }

    /// Parameters and optimizer state accumulate rounding over the updates before them.
    const fn accumulates(self) -> bool {
        matches!(
            self,
            Self::Parameter
                | Self::FirstMoment
                | Self::SecondMoment
                | Self::SecondMomentMax
                | Self::Velocity
                | Self::RunningMean
                | Self::RunningVariance
        )
    }
}

/// A named run of consecutive values of one update.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Segment {
    pub name: String,
    pub step: usize,
    pub group: Group,
    pub len: usize,
    /// Declared depth of the longest contraction/reduction chain that produces the values.
    pub depth: u64,
}

pub(super) struct Builder {
    segments: Vec<Segment>,
    pub(super) step: usize,
}

impl Builder {
    pub(super) fn push(&mut self, (name, group): (&str, Group), (len, depth): (usize, u64)) {
        let scale = if group.accumulates() {
            self.step as u64 + 1
        } else {
            1
        };

        self.segments.push(Segment {
            name: name.to_owned(),
            step: self.step,
            group,
            len,
            depth: depth * scale,
        });
    }
}

/// Depths of the groups of one workload.
struct Depths {
    loss: u64,
    gradient: u64,
    output: u64,
    input_gradient: u64,
}

fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl WorkloadSpec {
    /// Every segment of the pack, update after update.
    pub fn layout(&self) -> Vec<Segment> {
        let mut builder = Builder {
            segments: Vec::new(),
            step: 0,
        };

        for step in 0..self.steps {
            builder.step = step;
            match &self.workload {
                Workload::Lstm(spec) => spec.layout(&mut builder),
                Workload::Gru(spec) => spec.layout(&mut builder),
                Workload::Rnn(spec) => spec.layout(&mut builder),
                Workload::GroupNorm(spec) => spec.layout(&mut builder),
                Workload::Embedding(spec) => spec.layout(&mut builder),
                Workload::Bce(spec) => spec.layout(&mut builder),
                Workload::Kl(spec) => spec.layout(&mut builder),
                Workload::Regression(spec) => spec.layout(&mut builder),
                Workload::Mlp(mlp) => mlp.layout(&mut builder),
                Workload::ClassLoss(class) => class.layout(&mut builder),
                Workload::Cnn(cnn) => cnn.layout(&mut builder),
                Workload::Norm(norm) => norm.layout(&mut builder),
                Workload::Transformer(transformer) => transformer.layout(&mut builder),
            }
        }

        if let Workload::Norm(norm) = &self.workload {
            builder.step = self.steps;
            norm.layout_evaluation(&mut builder);
        }

        builder.segments
    }

    /// Number of values in the pack.
    pub fn pack_len(&self) -> usize {
        self.layout().iter().map(|segment| segment.len).sum()
    }

    /// Number of values a run limited to `scope` packs: the segments of its groups.
    pub fn scope_len(&self, scope: Scope) -> usize {
        self.layout()
            .iter()
            .filter(|segment| scope.includes(segment.group))
            .map(|segment| segment.len)
            .sum()
    }
}

impl MlpSpec {
    fn depths(&self, batches: &[usize]) -> Depths {
        let [input, hidden, output] = self.widths.map(|width| width as u64);
        let rows: u64 = batches.iter().map(|rows| *rows as u64).sum();
        let forward = input + hidden + ELEMENTWISE_STAGES;
        let accumulation = u64::from(self.skip_zero_grad);

        Depths {
            loss: forward + rows * output + ELEMENTWISE_STAGES,
            gradient: forward + output + rows + ELEMENTWISE_STAGES + accumulation,
            output: forward,
            input_gradient: forward + output + hidden + ELEMENTWISE_STAGES,
        }
    }

    fn layout(&self, builder: &mut Builder) {
        let batches = self.batches_at(builder.step);
        let depths = self.depths(batches);
        let shapes = self.parameter_shapes();
        let outputs: usize = batches.iter().map(|rows| rows * self.widths[2]).sum();

        builder.push(("loss", Group::Loss), (1, depths.loss));
        builder.push(("flags", Group::Flags), (shapes.len(), 0));

        for (name, shape) in &shapes {
            builder.push((name, Group::Gradient), (numel(shape), depths.gradient));
        }

        builder.push(("output", Group::Output), (outputs, depths.output));

        for (index, rows) in batches.iter().enumerate() {
            let len = rows * self.widths[0];
            let name = format!("input.{index}");
            builder.push((&name, Group::InputGradient), (len, depths.input_gradient));
        }

        let state = match self.settings {
            MlpOptimizer::AdamW(settings) => [
                Some(Group::Parameter),
                Some(Group::FirstMoment),
                Some(Group::SecondMoment),
                settings.amsgrad.then_some(Group::SecondMomentMax),
            ],
            MlpOptimizer::RmsProp(settings) => [
                Some(Group::Parameter),
                Some(Group::SecondMoment),
                settings.centered.then_some(Group::FirstMoment),
                (settings.momentum > 0.0).then_some(Group::Velocity),
            ],
            MlpOptimizer::Adagrad(_) => [
                Some(Group::Parameter),
                Some(Group::SecondMoment),
                None,
                None,
            ],
        };

        for group in state.into_iter().flatten() {
            for (name, shape) in &shapes {
                builder.push((name, group), (numel(shape), depths.gradient));
            }
        }

        for (name, _) in &shapes {
            builder.push((name, Group::Count), (1, 0));
        }
    }
}

impl ClassSpec {
    fn depths(&self) -> Depths {
        let (classes, batch) = (self.classes as u64, self.batch as u64);
        let forward = classes + ELEMENTWISE_STAGES;

        Depths {
            loss: forward + batch + ELEMENTWISE_STAGES,
            gradient: forward + batch + ELEMENTWISE_STAGES,
            output: forward,
            input_gradient: 0,
        }
    }

    fn layout(&self, builder: &mut Builder) {
        let depths = self.depths();
        let len = self.batch * self.classes;

        builder.push(("loss", Group::Loss), (1, depths.loss));
        builder.push(("flags", Group::Flags), (1, 0));
        builder.push(("logits", Group::Gradient), (len, depths.gradient));
        builder.push(("losses", Group::Output), (self.batch, depths.output));
        builder.push(("logits", Group::Parameter), (len, depths.gradient));
        builder.push(("logits", Group::Velocity), (len, depths.gradient));
    }
}
