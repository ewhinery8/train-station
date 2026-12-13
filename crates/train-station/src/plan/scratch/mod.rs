//! Bounded deterministic packing of complete, closed CPU access intervals.

/// Planner-established storage lifetime; callers cannot opt values into scratch.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum RequestDisposition {
    Empty,
    Escaping,
    PrivateScratch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Request {
    pub(crate) disposition: RequestDisposition,
    pub(crate) bytes: usize,
    pub(crate) alignment: usize,
    pub(crate) first: usize,
    pub(crate) last: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ScratchPlacement {
    pub(crate) disposition: RequestDisposition,
    pub(crate) slot: usize,
    pub(crate) bytes: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct ScratchSlot {
    pub(crate) bytes: usize,
    pub(crate) alignment: usize,
    pub(crate) offset: usize,
}

/// One input pack's storage need at bind time: its payload bytes and the closed
/// interval of source nodes that read it, merged over every duplicate alias.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct PackNeed {
    pub(crate) bytes: usize,
    pub(crate) first: usize,
    pub(crate) last: usize,
}

/// Immutable placements for one concrete schedule in one host allocation domain.
#[derive(Debug)]
pub(crate) struct ScratchPlan {
    pub(crate) placements: Box<[ScratchPlacement]>,
    pub(crate) slots: Box<[ScratchSlot]>,
    bytes: usize,
    alignment: usize,
}

impl ScratchPlan {
    pub(crate) fn new(requests: &[Request]) -> Option<Self> {
        Self::with_budget(requests, 16_384)
    }

    fn with_budget(requests: &[Request], mut budget: usize) -> Option<Self> {
        let mut slots: Vec<ScratchSlot> = Vec::new();
        let mut occupants: Vec<Vec<usize>> = Vec::new();

        let mut placements: Vec<_> = requests
            .iter()
            .map(|request| ScratchPlacement {
                disposition: request.disposition,
                slot: usize::MAX,
                bytes: request.bytes,
            })
            .collect();

        let mut order: Vec<_> = (0..requests.len()).collect();
        order.sort_unstable_by_key(|&index| (requests[index].first, index));

        for index in order {
            let request = &requests[index];
            if request.disposition != RequestDisposition::PrivateScratch {
                continue;
            }

            let mut best = None;
            for (slot, members) in occupants.iter().enumerate() {
                let mut compatible = true;
                for &member in members {
                    if budget == 0 {
                        compatible = false;
                        break;
                    }

                    budget -= 1;
                    let other = requests[member];

                    // Closed intervals prohibit output/input overlap within a call.
                    if request.first <= other.last && other.first <= request.last {
                        compatible = false;
                        break;
                    }
                }

                if compatible {
                    let capacity = aligned(
                        slots[slot].bytes.max(request.bytes),
                        slots[slot].alignment.max(request.alignment),
                    )?;
                    let growth = capacity.saturating_sub(slots[slot].bytes);
                    let key = (growth, capacity, slot);

                    if best.is_none_or(|old| key < old) {
                        best = Some(key);
                    }
                }

                if budget == 0 {
                    break;
                }
            }

            let slot = if let Some((_, _, slot)) = best {
                slots[slot].bytes = aligned(
                    slots[slot].bytes.max(request.bytes),
                    slots[slot].alignment.max(request.alignment),
                )?;
                slots[slot].alignment = slots[slot].alignment.max(request.alignment);
                occupants[slot].push(index);
                slot
            } else {
                slots.push(ScratchSlot {
                    bytes: aligned(request.bytes, request.alignment)?,
                    alignment: request.alignment,
                    offset: 0,
                });
                occupants.push(vec![index]);
                slots.len() - 1
            };

            placements[index].slot = slot;
        }

        let mut bytes = 0usize;
        let mut alignment = 1;
        for slot in &mut slots {
            slot.offset = aligned(bytes, slot.alignment)?;
            bytes = slot.offset.checked_add(slot.bytes)?;
            alignment = alignment.max(slot.alignment);
        }

        // All requests use validated power-of-two alignment, and every placement
        // lies wholly within its single slot. Overflow declines scratch entirely.
        (bytes <= isize::MAX as usize).then(|| Self {
            placements: placements.into_boxed_slice(),
            slots: slots.into_boxed_slice(),
            bytes,
            alignment,
        })
    }

    #[inline]
    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub(crate) const fn alignment(&self) -> usize {
        self.alignment
    }

    pub(crate) fn physical(
        region: super::Region<'_>,
        (representations, last): (&[Option<super::layout::Representation>], &[usize]),
    ) -> Option<Self> {
        let specs = region.specs();
        let mut requests = Vec::with_capacity(specs.len() * 2);
        let mut producers = vec![None; specs.len()];

        for (ordinal, node) in region.nodes().iter().enumerate() {
            producers[node.outputs()[0].index()] = Some(ordinal);
        }

        for (slot, spec) in specs.iter().enumerate() {
            let producer = producers[slot];
            let representation = representations[slot].as_ref().filter(|representation| {
                representation.preparation == super::layout::Preparation::Producer
            });
            let bytes =
                representation.map_or_else(|| spec.layout.checkout_bytes(4), |value| value.bytes);

            requests.push(Request {
                disposition: if spec.layout.numel() == 0 {
                    RequestDisposition::Empty
                } else if producer.is_none()
                    || region.outputs().iter().any(|value| value.index() == slot)
                {
                    RequestDisposition::Escaping
                } else {
                    RequestDisposition::PrivateScratch
                },
                bytes,
                alignment: 64,
                first: producer.unwrap_or(0),
                last: last[slot].max(producer.unwrap_or(0)),
            });
        }

        for (slot, representation) in representations.iter().enumerate() {
            let packed = representation
                .as_ref()
                .filter(|value| value.preparation == super::layout::Preparation::Pack);

            requests.push(Request {
                // An input pack may outlive the call in the packed cache, and the
                // compiled plan is shared by owners with different cache policies,
                // so it cannot be decided here. Bind time places the packs the
                // owner's cache cannot retain with [`Self::workspace`].
                disposition: if packed.is_some() && slot < region.inputs().len() {
                    RequestDisposition::Escaping
                } else if packed.is_some() {
                    RequestDisposition::PrivateScratch
                } else {
                    RequestDisposition::Empty
                },
                bytes: packed.map_or(0, |value| value.bytes),
                alignment: 64,
                first: packed.map_or(0, |value| value.first),
                last: packed.map_or(0, |value| value.last),
            });
        }

        Self::new(&requests)
    }

    /// The invocation workspace of the input packs one owner's cache cannot retain,
    /// indexed by input slot. A `None` need is an empty request. Packs whose closed
    /// intervals are disjoint share a slot; the plan is built per call from the
    /// owner's actual retention decision and never stored in a compiled plan.
    /// `None` when the span overflows, which declines the workspace.
    pub(crate) fn workspace(needs: &[Option<PackNeed>]) -> Option<Self> {
        let requests: Vec<_> = needs
            .iter()
            .map(|need| match need {
                Some(need) => Request {
                    disposition: RequestDisposition::PrivateScratch,
                    bytes: need.bytes,
                    alignment: 64,
                    first: need.first,
                    last: need.last,
                },
                None => Request {
                    disposition: RequestDisposition::Empty,
                    bytes: 0,
                    alignment: 64,
                    first: 0,
                    last: 0,
                },
            })
            .collect();
        Self::new(&requests)
    }

    /// Shared recipes ordered by configuration, then actual gathered-input count.
    /// Capacity remains an admission bound; each recipe owns only its live slots.
    pub(crate) fn tiled_variants(
        configurations: &[crate::kernel::KernelConfiguration],
        (scratch_slots, gather_capacity): (usize, usize),
    ) -> Option<Box<[Self]>> {
        configurations
            .iter()
            .flat_map(|configuration| {
                (0..=gather_capacity)
                    .map(move |gathered| Self::tiled(*configuration, scratch_slots + gathered))
            })
            .collect::<Option<Vec<_>>>()
            .map(Vec::into_boxed_slice)
    }

    pub(crate) fn tiled(
        configuration: crate::kernel::KernelConfiguration,
        slots: usize,
    ) -> Option<Self> {
        let bytes = usize::from(configuration.tile_n()).checked_mul(4)?;
        let count = (configuration.workers() as usize).checked_mul(slots)?;
        Self::new(&vec![
            Request {
                disposition: RequestDisposition::PrivateScratch,
                bytes,
                alignment: 64,
                first: 0,
                last: usize::MAX,
            };
            count
        ])
    }
}

fn aligned(bytes: usize, alignment: usize) -> Option<usize> {
    bytes
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
}

#[inline]
pub(crate) fn enabled() -> bool {
    #[cfg(any(test, feature = "validation"))]
    {
        !WHOLE.get()
    }

    #[cfg(not(any(test, feature = "validation")))]
    {
        true
    }
}

#[cfg(any(test, feature = "validation"))]
thread_local! { static WHOLE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(any(test, feature = "validation"))]
pub(crate) fn whole<T>(body: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            WHOLE.set(self.0);
        }
    }

    let _reset = Reset(WHOLE.replace(true));
    body()
}

#[cfg(test)]
pub(crate) mod tests;
