//! Size-class geometry of the pool's ready cache.
//!
//! Pure const geometry and the `cache_class` lookup: which `(bytes, alignment)`
//! class can serve a request. Returned headers must meet that class's capacity
//! and allocated alignment before publication. No pool state lives here.
//! Alignment follows the rounded capacity, matching the table even when a
//! sub-cache-line request rounds up to the 64-byte bin.

use crate::memory::policy::WasteRatio;

pub(in crate::memory::pool) const CLASS_COUNT: usize = class_count();
/// Largest geometric class. Payloads above this stay exact-sized. They are
/// retained on `Pool::large` only while the step-47 cache cap can charge them.
pub(super) const MAX_CLASS_SIZE: usize = 64 * 1024 * 1024;
const GEOMETRIC_ORIGIN: usize = 4096;
const SUBCLASSES: usize = 4;
const MIN_CLASS_SIZE: usize = 8;
const MAX_ALIGN: usize = 64;
const PAYLOAD_ALIGN: usize = 64;

/// Minimum capacity and allocated alignment guaranteed by a bin's published blocks.
pub(super) struct CacheClass {
    pub(super) index: usize,
    pub(super) bytes: usize,
    pub(super) alignment: usize,
}

pub(super) fn cache_class(bytes: usize, alignment: usize, waste: WasteRatio) -> Option<CacheClass> {
    #[cfg(all(test, feature = "validation"))]
    crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
        counts.class_lookups += 1
    });

    if bytes == 0 || bytes > MAX_CLASS_SIZE {
        return None;
    }
    if alignment == 0 || !alignment.is_power_of_two() || alignment > MAX_ALIGN {
        return None;
    }

    let rounded = round_size(bytes)?;
    let align = if rounded >= PAYLOAD_ALIGN {
        PAYLOAD_ALIGN
    } else {
        alignment
    };

    if !waste.admits(bytes, rounded) {
        return None;
    }

    let index = CLASS_TABLE.iter().position(|&(size, class_align)| {
        #[cfg(all(test, feature = "validation"))]
        crate::memory::pool::siding::tests::lookup_validation::record(|counts| {
            counts.class_entries += 1
        });
        size == rounded && class_align == align
    })?;

    Some(CacheClass {
        index,
        bytes: rounded,
        alignment: align,
    })
}

const fn class_count() -> usize {
    let mut count = 0usize;
    let mut size = MIN_CLASS_SIZE;

    while size < PAYLOAD_ALIGN {
        let mut align = 1usize;
        while align <= PAYLOAD_ALIGN {
            if align <= size || align == PAYLOAD_ALIGN {
                count += 1;
            }
            align *= 2;
        }
        size *= 2;
    }

    size = PAYLOAD_ALIGN;
    while size < GEOMETRIC_ORIGIN {
        count += 1;
        size *= 2;
    }

    let mut base = GEOMETRIC_ORIGIN;
    loop {
        let mut sub = 0usize;
        while sub < SUBCLASSES {
            let class = base / SUBCLASSES * (SUBCLASSES + sub);
            if class > MAX_CLASS_SIZE {
                return count;
            }
            count += 1;
            sub += 1;
        }

        if base > MAX_CLASS_SIZE / 2 {
            return count;
        }
        base *= 2;
    }
}

const CLASS_TABLE: [(usize, usize); CLASS_COUNT] = class_table();

const fn class_table() -> [(usize, usize); CLASS_COUNT] {
    let mut table = [(0usize, 0usize); CLASS_COUNT];
    let mut cursor = 0usize;
    let mut size = MIN_CLASS_SIZE;

    while size < PAYLOAD_ALIGN {
        let mut align = 1usize;
        while align <= PAYLOAD_ALIGN {
            if align <= size || align == PAYLOAD_ALIGN {
                table[cursor] = (size, align);
                cursor += 1;
            }
            align *= 2;
        }
        size *= 2;
    }

    size = PAYLOAD_ALIGN;
    while size < GEOMETRIC_ORIGIN {
        table[cursor] = (size, PAYLOAD_ALIGN);
        cursor += 1;
        size *= 2;
    }

    let mut base = GEOMETRIC_ORIGIN;
    while cursor < CLASS_COUNT {
        let mut sub = 0usize;
        while sub < SUBCLASSES && cursor < CLASS_COUNT {
            let class = base / SUBCLASSES * (SUBCLASSES + sub);
            if class > MAX_CLASS_SIZE {
                return table;
            }
            table[cursor] = (class, PAYLOAD_ALIGN);
            cursor += 1;
            sub += 1;
        }

        if base > MAX_CLASS_SIZE / 2 {
            break;
        }
        base *= 2;
    }

    table
}

fn round_size(bytes: usize) -> Option<usize> {
    if bytes == 0 || bytes > MAX_CLASS_SIZE {
        return None;
    }

    if bytes <= 2048 {
        return Some(bytes.next_power_of_two().max(MIN_CLASS_SIZE));
    }

    if bytes <= GEOMETRIC_ORIGIN {
        return Some(GEOMETRIC_ORIGIN);
    }

    let mut base = GEOMETRIC_ORIGIN;
    loop {
        let mut sub = 0usize;
        while sub < SUBCLASSES {
            let class = base / SUBCLASSES * (SUBCLASSES + sub);
            if class >= bytes {
                return (class <= MAX_CLASS_SIZE).then_some(class);
            }
            sub += 1;
        }

        if base > MAX_CLASS_SIZE / 2 {
            return None;
        }
        base *= 2;
    }
}
