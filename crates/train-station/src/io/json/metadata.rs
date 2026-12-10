//! Bounded optional document metadata and its writer-side selection.
use std::io::Write;

use crate::io::json::format::Formatter;
use crate::io::json::schema::{METADATA_FIELDS, SOURCE_FIELDS};
use crate::io::limits::limit;
use crate::io::{IoError, JsonValue, Limits};

/// Accounting weight of one nonstring value or container (see the schema document).
pub(in crate::io) const NODE: usize = 8;
const NAME: usize = METADATA_FIELDS[0].len();
const TAGS: usize = METADATA_FIELDS[1].len();
const SOURCE: usize = METADATA_FIELDS[2].len();
const APPLICATION: usize = METADATA_FIELDS[3].len();
const DEVICE: usize = SOURCE_FIELDS[0].len();
const TRACKING: usize = SOURCE_FIELDS[1].len();

/// Optional descriptive fields. Hints never restore a device, gradient graph or tracking.
/// An absent metadata member loads as the empty value.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct JsonMetadata {
    pub(in crate::io) name: Option<String>,
    pub(in crate::io) tags: Vec<String>,
    pub(in crate::io) source_device: Option<String>,
    pub(in crate::io) tracking: Option<bool>,
    pub(in crate::io) application: Option<JsonValue>,
}

impl JsonMetadata {
    #[inline]
    /// Creates metadata with no descriptive fields.
    pub const fn new() -> Self {
        Self {
            name: None,
            tags: Vec::new(),
            source_device: None,
            tracking: None,
            application: None,
        }
    }

    #[inline]
    /// Sets the optional descriptive tensor name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    #[inline]
    /// Replaces the descriptive tags in their supplied order.
    pub fn with_tags(mut self, tags: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.tags = tags.into_iter().map(Into::into).collect();
        self
    }

    /// Descriptive source device label, such as `cuda:0`.
    #[inline]
    pub fn with_source_device(mut self, device: impl Into<String>) -> Self {
        self.source_device = Some(device.into());
        self
    }

    /// Descriptive gradient-tracking hint of the saved tensor.
    #[inline]
    pub const fn with_tracking(mut self, tracking: bool) -> Self {
        self.tracking = Some(tracking);
        self
    }

    /// Application data: ordinary JSON within the writer and reader limits. Numbers whose
    /// exactness matters beyond binary64 should be strings. Object members are key-sorted.
    #[inline]
    pub fn with_application(mut self, application: JsonValue) -> Self {
        self.application = Some(application);
        self
    }

    #[inline]
    /// Optional descriptive tensor name.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    #[inline]
    /// Descriptive tags in their stored order.
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    #[inline]
    /// Saved source-device hint; loading does not restore this placement.
    pub fn source_device(&self) -> Option<&str> {
        self.source_device.as_deref()
    }

    #[inline]
    /// Saved tracking hint; loading does not restore a gradient graph.
    pub const fn tracking(&self) -> Option<bool> {
        self.tracking
    }

    #[inline]
    /// Optional application-defined JSON data.
    pub const fn application(&self) -> Option<&JsonValue> {
        self.application.as_ref()
    }
}

/// Allowlist of supplied metadata fields the writer serializes. Default selects none.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct MetadataFields {
    /// Serialize the supplied descriptive name.
    pub name: bool,
    /// Serialize the supplied tags.
    pub tags: bool,
    /// Source device and tracking hints.
    pub source: bool,
    /// Serialize the supplied application JSON data.
    pub application: bool,
}

impl MetadataFields {
    /// Selects every supported descriptive metadata field.
    pub const ALL: Self = Self {
        name: true,
        tags: true,
        source: true,
        application: true,
    };
}

/// Accounting size and container nesting of a value, or a limit error once over budget.
/// Iterative so a hostile caller-built value cannot exhaust the stack.
pub(in crate::io) fn measure(value: &JsonValue, budget: usize) -> Result<(usize, usize), IoError> {
    let mut cost = 0usize;
    let mut nesting = 0usize;
    let mut pending = vec![(value, 0usize)];

    while let Some((value, depth)) = pending.pop() {
        match value {
            JsonValue::Null | JsonValue::Bool(_) => cost += NODE,
            JsonValue::Number(number) => cost += NODE + number.as_str().len(),
            JsonValue::String(text) => cost += text.len(),
            JsonValue::Array(items) => {
                cost += NODE;
                nesting = nesting.max(depth + 1);
                pending.extend(items.iter().map(|item| (item, depth + 1)));
            }
            JsonValue::Object(members) => {
                cost += NODE;
                nesting = nesting.max(depth + 1);
                for (key, member) in members {
                    cost += key.len();
                    pending.push((member, depth + 1));
                }
            }
        }

        if cost > budget {
            return Err(limit("metadata exceeds policy"));
        }
    }

    Ok((cost, nesting))
}

/// Writer view of the selected members and their checked accounting.
pub(in crate::io) struct Selection<'a> {
    metadata: &'a JsonMetadata,
    fields: MetadataFields,
}

impl<'a> Selection<'a> {
    /// Validates the selected members against `limits`. `None` means nothing is written.
    pub(in crate::io) fn plan(
        metadata: &'a JsonMetadata,
        fields: MetadataFields,
        limits: Limits,
    ) -> Result<Option<(Self, usize)>, IoError> {
        let selected = Self { metadata, fields };
        let name = metadata.name.as_deref().filter(|_| fields.name);
        let tags = if fields.tags { &metadata.tags[..] } else { &[] };
        let device = metadata.source_device.as_deref().filter(|_| fields.source);
        let tracking = metadata.tracking.filter(|_| fields.source);
        let application = metadata.application.as_ref().filter(|_| fields.application);

        if name.is_none()
            && tags.is_empty()
            && device.is_none()
            && tracking.is_none()
            && application.is_none()
        {
            return Ok(None);
        }

        let budget = limits.spec().metadata_bytes;
        let mut cost = NODE;
        let mut depth = 2;

        for text in name
            .into_iter()
            .chain(tags.iter().map(String::as_str))
            .chain(device)
        {
            limits.check_name(text)?;
        }

        if let Some(text) = name {
            cost += NAME + text.len();
        }
        if !tags.is_empty() {
            cost += TAGS + NODE + tags.iter().map(String::len).sum::<usize>();
            depth = 3;
        }
        if device.is_some() || tracking.is_some() {
            cost += SOURCE + NODE;
            cost += device.map_or(0, |text| DEVICE + text.len());
            cost += tracking.map_or(0, |_| TRACKING + NODE);
            depth = 3;
        }

        if let Some(value) = application {
            let (value_cost, nesting) = measure(value, budget.saturating_sub(cost))?;
            cost += APPLICATION + value_cost;
            depth = depth.max(2 + nesting);
        }

        if cost > budget {
            return Err(limit("metadata exceeds policy"));
        }

        limits.check_depth(depth)?;
        Ok(Some((selected, cost)))
    }

    pub(in crate::io) fn write<W: Write>(
        &self,
        formatter: &mut Formatter<W>,
    ) -> Result<(), IoError> {
        let (metadata, fields) = (self.metadata, self.fields);
        formatter.begin_object()?;
        let mut populated = false;

        if let Some(name) = metadata.name.as_deref().filter(|_| fields.name) {
            formatter.member(&mut populated, METADATA_FIELDS[0])?;
            formatter.string(name)?;
        }

        if fields.tags && !metadata.tags.is_empty() {
            formatter.member(&mut populated, METADATA_FIELDS[1])?;
            formatter.begin_array()?;
            let mut tags_populated = false;

            for tag in &metadata.tags {
                formatter.element(&mut tags_populated)?;
                formatter.string(tag)?;
            }

            formatter.end_array(tags_populated)?;
        }

        let device = metadata.source_device.as_deref().filter(|_| fields.source);
        let tracking = metadata.tracking.filter(|_| fields.source);

        if device.is_some() || tracking.is_some() {
            formatter.member(&mut populated, METADATA_FIELDS[2])?;
            formatter.begin_object()?;
            let mut source_populated = false;

            if let Some(device) = device {
                formatter.member(&mut source_populated, SOURCE_FIELDS[0])?;
                formatter.string(device)?;
            }

            if let Some(tracking) = tracking {
                formatter.member(&mut source_populated, SOURCE_FIELDS[1])?;
                formatter.raw(if tracking { b"true" } else { b"false" })?;
            }

            formatter.end_object(source_populated)?;
        }

        if let Some(application) = metadata.application.as_ref().filter(|_| fields.application) {
            formatter.member(&mut populated, METADATA_FIELDS[3])?;
            formatter.value(application)?;
        }

        formatter.end_object(populated)
    }
}
