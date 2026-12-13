//! The timing schedule's work item: one planned row and its operand description.

use crate::benchmark::timing::literal::Literal;
use crate::worker::{CaseRequest, TimingPattern, TimingScope};

#[derive(Clone)]
pub(in crate::benchmark) struct WorkItem {
    pub exact: Option<CaseRequest>,
    pub frozen_shape_class: Option<String>,
    pub case_id: String,
    pub operation: &'static str,
    pub scope: TimingScope,
    pub workers: u32,
    pub rank_a: u8,
    pub dims_a: [u32; 3],
    pub rank_b: u8,
    pub dims_b: [u32; 3],
    /// Owner threads for one sample. `0` runs the single-owner repeat loop.
    /// `u32::MAX` uses one owner per logical CPU.
    pub fanout: u32,
    pub class_name: &'static str,
    pub attributes: &'static [u8],
    pub boolean: bool,
    /// Validation-side FLOPs per output element for forward scopes (arithmetic
    /// declaration). `None` keeps the SelectedPath estimate.
    pub flops_per_element: Option<u32>,
    /// Bit 0 requests the left derivative; bit 1 requests the right.
    pub tracking: u8,
    pub pattern: TimingPattern,
    /// Dtypes and values of an exact two-input literal. `None` leaves generated rows, including
    /// `add`/`sub`/`mul`/`div` and their `_f64`/`_int` forms, on an empty fixture.
    pub literal: Option<Literal>,
}

impl WorkItem {
    pub(in crate::benchmark) fn classify_frozen(
        operation: &str,
        stages: &crate::worker::stages::StageSet,
    ) -> String {
        let mut classes = stages.stages().iter().map(|stage| {
            crate::benchmark::eligibility::fixture_shape_class(operation, stage.inputs())
        });
        let class = classes.next().expect("validated lifecycle owns its stages");
        if classes.all(|other| other == class) {
            class
        } else {
            "mixed-stage-layouts".into()
        }
    }

    /// The output stores F64 (every F64-matrix operation except the narrowing cast).
    pub(in crate::benchmark) fn wide_output(&self) -> bool {
        self.operation.ends_with("_f64") && self.operation != "cast_f64_to_f32"
            || self.operation == "cast_f32_to_f64"
    }

    /// Layout class keyed against validated cases.
    pub(in crate::benchmark) fn shape_class(&self) -> String {
        if let Some(class) = &self.frozen_shape_class {
            return class.clone();
        }
        if self.exact.is_some() {
            return self.class_name.to_string();
        }
        if matches!(
            self.pattern,
            TimingPattern::Transposed
                | TimingPattern::PlannedTransposed
                | TimingPattern::ConvChannelsLast
        ) || self.pattern.source_transposed()
            || self.literal.is_some_and(|literal| literal.is_strided())
        {
            return "strided".to_string();
        }
        if crate::worker::training_timing::handles(self.operation) {
            let shapes = self.operands();
            return if shapes
                .first()
                .is_some_and(|first| shapes.iter().all(|shape| shape == first))
            {
                "contiguous-same".to_string()
            } else {
                "contiguous-mixed".to_string()
            };
        }
        if matches!(self.operation, "matmul" | "matmul_f64") {
            format!("contiguous-mm{}x{}", self.rank_a, self.rank_b)
        } else if self.rank_b == 0 || (self.rank_a, self.dims_a) == (self.rank_b, self.dims_b) {
            "contiguous-same".to_string()
        } else {
            "contiguous-mixed".to_string()
        }
    }

    pub(in crate::benchmark) const fn base(
        case_id: String,
        operation: &'static str,
        class_name: &'static str,
    ) -> Self {
        Self {
            exact: None,
            frozen_shape_class: None,
            case_id,
            operation,
            scope: TimingScope::ForwardWarm,
            workers: 0,
            rank_a: 1,
            dims_a: [8, 1, 1],
            rank_b: 0,
            dims_b: [1, 1, 1],
            fanout: 0,
            class_name,
            attributes: &[],
            boolean: false,
            flops_per_element: None,
            tracking: 3,
            pattern: TimingPattern::Repeated,
            literal: None,
        }
    }
}
