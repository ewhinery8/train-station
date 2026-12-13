//! Existing byte-stream calibration and its allowed-CPU affinity sweep.

use std::{hint::black_box, time::Instant};

use train_station::runtime::HardwareProfile;

use super::{CpuBand, median};

struct AffinityRestore {
    original: Box<[u32]>,
    active: bool,
}

impl AffinityRestore {
    fn restore(&mut self) -> bool {
        if !self.active {
            return true;
        }
        let restored = HardwareProfile::set_current_thread_affinity(&self.original);
        self.active = !restored;
        restored
    }
}

impl Drop for AffinityRestore {
    fn drop(&mut self) {
        assert!(
            self.restore(),
            "could not restore probe thread CPU affinity"
        );
    }
}

/// For unpinned workers, the declared host-attainable serial ceiling is the
/// highest median among every CPU in their allowed mask. Each CPU is pinned
/// for all independent repeats; no individual fast sample is selected.
pub(super) fn per_cpu_rates(spec: (&str, u64, u32), allowed: &[u32]) -> Option<Vec<CpuBand>> {
    let (op, working, repeats) = spec;
    let original = HardwareProfile::current_thread_affinity_cpus()?;

    if original.is_empty() || original.as_ref() != allowed {
        return None;
    }

    let mut restore = AffinityRestore {
        original,
        active: true,
    };
    let mut rates = Vec::with_capacity(allowed.len());

    for &cpu_id in allowed {
        if !HardwareProfile::set_current_thread_affinity(&[cpu_id]) {
            return None;
        }

        let samples: Vec<_> = (0..repeats).map(|_| stream_rate(op, working)).collect();
        rates.push(CpuBand {
            cpu_id,
            median_bytes_per_second: median(&samples),
            samples,
        });
    }

    restore.restore().then_some(rates)
}

pub(super) fn probe_work(op: &str) -> &'static str {
    match op {
        "map" | "triad" => {
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                return "avx2_xor";
            }
            "scalar_xor"
        }
        "copy" => "copy_from_slice",
        "read" => "four_xor_accumulators",
        "write" => "four_u64_stores",
        _ => "unknown",
    }
}

/// Every op touches the recorded `working` footprint. Copy and XOR map use one
/// source plus one destination; XOR triad uses two sources plus one destination.
/// One untimed trip faults the pages in before the clocked block.
pub(super) fn stream_rate(op: &str, working: u64) -> f64 {
    let streams = match op {
        "copy" | "map" => 2,
        "triad" => 3,
        _ => 1,
    };
    let len = (working / streams).max(64) as usize;
    let mut source_storage = vec![0x55u8; len + 63];
    let source: &[u8] = aligned_window(&mut source_storage, len);
    let mut second_storage = if op == "triad" {
        vec![0xaau8; len + 63]
    } else {
        Vec::new()
    };
    let second: &[u8] = if op == "triad" {
        aligned_window(&mut second_storage, len)
    } else {
        &[]
    };
    let mut dest_storage = vec![0u8; len + 63];
    let dest = aligned_window(&mut dest_storage, len);

    let mut trip = |sink: &mut u64| {
        *sink ^= match op {
            "write" => write_bytes(dest),
            "copy" => copy_bytes(source, dest),
            "map" => xor_bytes(black_box(source), None, dest),
            "triad" => xor_bytes(black_box(source), Some(black_box(second)), dest),
            _ => read_bytes(source),
        };
    };

    let mut sink = 0u64;
    trip(&mut sink);

    let started = Instant::now();
    let mut trips = 0u32;

    loop {
        trip(&mut sink);
        trips += 1;
        if (trips >= 3 && started.elapsed().as_millis() >= 20) || trips >= 100_000 {
            break;
        }
    }

    black_box(sink);
    let seconds = started.elapsed().as_secs_f64().max(1e-9);
    (len as f64) * f64::from(trips) * streams as f64 / seconds
}

fn aligned_window(storage: &mut [u8], len: usize) -> &mut [u8] {
    let offset = storage.as_ptr().align_offset(64);
    &mut storage[offset..offset + len]
}

/// Independent bitwise streaming work with the same number of distinct byte
/// streams as the Boolean candidate. XOR avoids copying the candidate op.
fn xor_bytes(source: &[u8], second: Option<&[u8]>, dest: &mut [u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 detection precedes this call; all pointers stay
        // within equal-length allocated slices and unaligned access is used.
        unsafe { xor_bytes_avx2(source, second, dest) };
        return edge_sink(black_box(dest));
    }

    for (index, output) in dest.iter_mut().enumerate() {
        *output = source[index] ^ second.map_or(0xa5, |bytes| bytes[index]);
    }

    edge_sink(black_box(dest))
}

/// # Safety
///
/// The caller must have detected `avx2` on this host.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_bytes_avx2(source: &[u8], second: Option<&[u8]>, dest: &mut [u8]) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_set1_epi8, _mm256_storeu_si256, _mm256_xor_si256,
    };

    if let Some(second) = second {
        // SAFETY: caller checked AVX2 and stream bounds are checked by the loops.
        unsafe { xor_triad_avx2(source, second, dest) };
        return;
    }

    let len = source.len().min(dest.len());
    let vectors = len / 32;

    for index in 0..vectors {
        let offset = index * 32;

        // SAFETY: offset+32 <= len for each vector and all loads are unaligned.
        unsafe {
            let left = _mm256_loadu_si256(source.as_ptr().add(offset).cast::<__m256i>());
            let right = _mm256_set1_epi8(-91);
            _mm256_storeu_si256(
                dest.as_mut_ptr().add(offset).cast::<__m256i>(),
                _mm256_xor_si256(left, right),
            );
        }
    }

    for index in vectors * 32..len {
        dest[index] = source[index] ^ 0xa5;
    }
}

/// # Safety
///
/// The caller must have detected `avx2` on this host.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xor_triad_avx2(source: &[u8], second: &[u8], dest: &mut [u8]) {
    use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256};

    let len = source.len().min(second.len()).min(dest.len());
    let vectors = len / 32;

    for index in 0..vectors {
        let offset = index * 32;

        // SAFETY: offset+32 <= len and unaligned loads/stores are used.
        unsafe {
            let left = _mm256_loadu_si256(source.as_ptr().add(offset).cast::<__m256i>());
            let right = _mm256_loadu_si256(second.as_ptr().add(offset).cast::<__m256i>());
            _mm256_storeu_si256(
                dest.as_mut_ptr().add(offset).cast::<__m256i>(),
                _mm256_xor_si256(left, right),
            );
        }
    }

    for index in vectors * 32..len {
        dest[index] = source[index] ^ second[index];
    }
}

fn read_bytes(buf: &[u8]) -> u64 {
    let mut acc = [0u64; 4];
    let (chunks, _) = buf.as_chunks::<32>();

    for chunk in chunks {
        acc[0] ^= load_u64(chunk, 0);
        acc[1] ^= load_u64(chunk, 8);
        acc[2] ^= load_u64(chunk, 16);
        acc[3] ^= load_u64(chunk, 24);
    }

    black_box(acc[0] ^ acc[1] ^ acc[2] ^ acc[3])
}

fn write_bytes(buf: &mut [u8]) -> u64 {
    let mut acc = 1u64;
    let (chunks, _) = buf.as_chunks_mut::<32>();

    for chunk in chunks {
        acc = acc.wrapping_add(0x9E37_79B9);
        store_u64(chunk, 0, acc);
        store_u64(chunk, 8, acc.rotate_left(7));
        store_u64(chunk, 16, acc.rotate_left(13));
        store_u64(chunk, 24, acc.rotate_left(19));
    }

    // An opaque use of the whole buffer keeps every store without re-reading it.
    edge_sink(black_box(buf))
}

fn copy_bytes(source: &[u8], dest: &mut [u8]) -> u64 {
    let len = source.len().min(dest.len());
    dest[..len].copy_from_slice(&source[..len]);
    edge_sink(black_box(dest))
}

fn edge_sink(buf: &[u8]) -> u64 {
    let first = buf.first().copied().unwrap_or(0);
    let last = buf.last().copied().unwrap_or(0);
    u64::from(first) << 8 | u64::from(last)
}

fn load_u64(bytes: &[u8], offset: usize) -> u64 {
    let mut lane = [0u8; 8];
    lane.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(lane)
}

fn store_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests;
