//! Exact portable provider assignments, checked once at import rather than dispatch.

use std::collections::HashMap;

use crate::runtime::Catalog;
use crate::runtime::tuning::transfer::MAX_BLOB_BYTES;
use crate::runtime::tuning::wire::Writer;

/// An absent or ambiguous identity makes the catalog's timings nonportable.
/// Manifest slots follow first-registration order. Run lengths keep a large catalog
/// of one provider compact while preserving the exact assignment at every index.
pub(super) fn encode(catalog: &Catalog) -> Option<Vec<u8>> {
    let mut providers = HashMap::new();
    let mut out = Writer::new();
    // Preserve role boundaries and the assignment at every selection index.
    out.u32(u32::try_from(catalog.kernels.len()).ok()?);
    out.u32(u32::try_from(catalog.generators.len()).ok()?);
    out.u32(u32::try_from(catalog.lowerings.len()).ok()?);

    let mut previous = None;
    let mut count = 0u32;
    let assignments = catalog
        .kernels
        .iter()
        .map(|kernel| kernel.provider())
        .chain(
            catalog
                .generators
                .iter()
                .map(|generator| generator.spec.provider),
        )
        .chain(catalog.lowerings.iter().map(|lowering| lowering.provider()));

    for provider in assignments {
        let name = provider.portable_name()?;
        let (namespace, implementation) = name.split_once("::")?;

        if namespace.is_empty()
            || implementation.is_empty()
            || name.len() > usize::from(u16::MAX)
            || provider.version.len() > usize::from(u16::MAX)
        {
            return None;
        }

        let next = providers.len() as u32;
        let (type_id, slot) = providers
            .entry((name, provider.version))
            .or_insert((provider.type_id, next));
        if *type_id != provider.type_id {
            return None;
        }

        if previous == Some(*slot) {
            count += 1;
            continue;
        }
        if previous.is_some() {
            out.u32(count);
        }
        out.u32(*slot);
        if *slot == next {
            out.field(name.as_bytes());
            out.field(provider.version.as_bytes());
        }
        previous = Some(*slot);
        count = 1;

        // Include the pending run length and leave half the blob budget for records.
        if out.len() + 4 > MAX_BLOB_BYTES / 2 {
            return None;
        }
    }

    if previous.is_some() {
        out.u32(count);
    }

    Some(out.into_bytes())
}
