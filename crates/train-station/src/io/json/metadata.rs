//! Optional descriptive metadata of a JSON tensor document.
use std::io::Write;

use crate::io::json::format::Formatter;
use crate::io::json::schema::{METADATA_FIELDS, SOURCE_FIELDS};
use crate::io::limits::{at_least, check, exceeded};
use crate::io::{IoError, JsonValue, Limits};

/// Accounting weight of one nonstring value or container (see the schema document).
pub(in crate::io) const NODE: usize = 8;
const NAME: usize = METADATA_FIELDS[0].len();
const TAGS: usize = METADATA_FIELDS[1].len();
const SOURCE: usize = METADATA_FIELDS[2].len();
const APPLICATION: usize = METADATA_FIELDS[3].len();
const DEVICE: usize = SOURCE_FIELDS[0].len();
const TRACKING: usize = SOURCE_FIELDS[1].len();

/// Optional descriptive metadata of a JSON tensor document: a name, tags, source-device and
/// gradient-tracking hints, and application data.
///
/// Loading never restores a device, gradient graph or gradient tracking from it; the writer
/// records a tensor's `requires_grad` outside the metadata, and loading restores that. A
/// document without metadata loads as the empty value. Writers include only the fields selected by
/// [`MetadataFields`].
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
    /// Creates empty metadata.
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
    /// Sets the tensor's descriptive name.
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

    /// Sets the source-device label, such as `cuda:0`. Descriptive only.
    #[inline]
    pub fn with_source_device(mut self, device: impl Into<String>) -> Self {
        self.source_device = Some(device.into());
        self
    }

    /// Sets the gradient-tracking hint: whether the saved tensor required gradients.
    /// Descriptive only; the restored `requires_grad` comes from the tensor itself.
    #[inline]
    pub const fn with_tracking(mut self, tracking: bool) -> Self {
        self.tracking = Some(tracking);
        self
    }

    /// Sets application data, any JSON value within the writer and reader limits. Store numbers
    /// that need more than binary64 precision as strings. Object members are written in key
    /// order.
    #[inline]
    pub fn with_application(mut self, application: JsonValue) -> Self {
        self.application = Some(application);
        self
    }

    #[inline]
    /// The descriptive name.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    #[inline]
    /// The tags, in the order supplied.
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    #[inline]
    /// The source-device hint. Loading does not restore this placement.
    pub fn source_device(&self) -> Option<&str> {
        self.source_device.as_deref()
    }

    #[inline]
    /// The gradient-tracking hint. Loading does not restore a gradient graph.
    pub const fn tracking(&self) -> Option<bool> {
        self.tracking
    }

    #[inline]
    /// The application data.
    pub const fn application(&self) -> Option<&JsonValue> {
        self.application.as_ref()
    }
}

/// Selects which fields of a [`JsonMetadata`] the writer serializes. The default selects none.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct MetadataFields {
    /// Write the name.
    pub name: bool,
    /// Write the tags.
    pub tags: bool,
    /// Write the source-device and tracking hints.
    pub source: bool,
    /// Write the application data.
    pub application: bool,
}

impl MetadataFields {
    /// Selects every field.
    pub const ALL: Self = Self {
        name: true,
        tags: true,
        source: true,
        application: true,
    };
}

/// Accounting size and container nesting of a value, or a limit error once over budget.
/// Iterative so a hostile caller-built value cannot exhaust the stack.
/// `spent` bytes of the `metadata_bytes` limit `budget` are already charged.
pub(in crate::io) fn measure(
    value: &JsonValue,
    (spent, budget): (usize, usize),
) -> Result<(usize, usize), IoError> {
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

        if spent.saturating_add(cost) > budget {
            return Err(exceeded(
                "metadata_bytes",
                budget,
                at_least(spent.saturating_add(cost)),
            ));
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
            let (value_cost, nesting) = measure(value, (cost + APPLICATION, budget))?;
            cost += APPLICATION + value_cost;
            depth = depth.max(2 + nesting);
        }

        check("metadata_bytes", budget, cost)?;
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
