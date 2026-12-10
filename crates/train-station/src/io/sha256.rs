//! SHA-256 derived from FIPS 180-4, §§4.1.2, 4.2.2, 5 and 6.2.
//!
//! Arithmetic: both bodies consume 64 payload bytes and perform 64 rounds per block.
//! Portable uses a 256-byte message schedule; SHA-NI uses a 64-byte vector ring,
//! 32 SHA256RNDS2 instructions and 12 each of SHA256MSG1/SHA256MSG2 per block.
//! Both read 256 constant bytes per block. Portable reads/writes the 32-byte chaining
//! state per block; SHA-NI retains it in registers across a compression call's blocks.
//! These are logical traffic counts, not measured DRAM traffic.

const INITIAL_STATE: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const ROUND_CONSTANTS: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Streaming SHA-256 of byte messages, with a 32-byte big-endian digest.
///
/// Uses portable integer arithmetic by default. `try_new_sha_ni` explicitly selects
/// SHA-NI when runtime detection permits it; default promotion awaits measurement.
/// No allocation or helper threads are needed. As in FIPS 180-4, messages must
/// contain fewer than 2^64 bits.
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffered: usize,
    length_bytes: u64,
    body: Body,
}

impl Sha256 {
    /// Starts a stream using portable compression.
    #[inline]
    pub const fn new() -> Self {
        Self::new_portable()
    }

    /// Selects SHA-NI once for this stream, if x86-64 `sha` and `sse4.1` are available.
    /// Returns `None` on other targets or when either feature is unavailable.
    pub fn try_new_sha_ni() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            return Some(Self {
                body: Body::ShaNi,
                ..Self::new_portable()
            });
        }

        None
    }

    /// Forces portable compression even on hosts supporting SHA-NI.
    #[inline]
    pub const fn new_portable() -> Self {
        Self {
            state: INITIAL_STATE,
            buffer: [0; 64],
            buffered: 0,
            length_bytes: 0,
            body: Body::Portable,
        }
    }

    /// Hashes a complete byte message.
    pub fn digest(bytes: &[u8]) -> [u8; 32] {
        let mut hasher = Self::new();
        hasher.update(bytes);
        hasher.finalize()
    }

    /// Appends bytes; empty updates leave the stream unchanged.
    pub fn update(&mut self, mut bytes: &[u8]) {
        self.length_bytes = self.length_bytes.wrapping_add(bytes.len() as u64);

        if self.buffered != 0 {
            let taken = bytes.len().min(64 - self.buffered);
            self.buffer[self.buffered..self.buffered + taken].copy_from_slice(&bytes[..taken]);
            self.buffered += taken;
            bytes = &bytes[taken..];

            if self.buffered != 64 {
                return;
            }

            self.body
                .compress(&mut self.state, std::slice::from_ref(&self.buffer));
            self.buffered = 0;
        }

        let (blocks, tail) = bytes.as_chunks::<64>();

        if !blocks.is_empty() {
            self.body.compress(&mut self.state, blocks);
        }

        self.buffer[..tail.len()].copy_from_slice(tail);
        self.buffered = tail.len();
    }

    /// Consumes this stream, applying SHA-256 padding exactly once.
    pub fn finalize(mut self) -> [u8; 32] {
        let length_bits = self.length_bytes.wrapping_mul(8).to_be_bytes();
        self.buffer[self.buffered] = 0x80;
        self.buffer[self.buffered + 1..].fill(0);

        if self.buffered >= 56 {
            self.body
                .compress(&mut self.state, std::slice::from_ref(&self.buffer));
            self.buffer.fill(0);
        }

        self.buffer[56..].copy_from_slice(&length_bits);
        self.body
            .compress(&mut self.state, std::slice::from_ref(&self.buffer));

        let mut digest = [0; 32];

        for (bytes, word) in digest.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *bytes = word.to_be_bytes();
        }

        digest
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum Body {
    Portable,
    #[cfg(target_arch = "x86_64")]
    ShaNi,
}

impl Body {
    fn compress(self, state: &mut [u32; 8], blocks: &[[u8; 64]]) {
        match self {
            Self::Portable => portable(state, blocks),
            #[cfg(target_arch = "x86_64")]
            Self::ShaNi => {
                // SAFETY: only try_new_sha_ni() constructs this variant, after
                // detecting both sha and sse4.1. Array slices bound all accesses.
                unsafe { sha_ni(state, blocks) };
            }
        }
    }
}

fn portable(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    for block in blocks {
        let mut schedule = [0u32; 64];

        for (word, bytes) in schedule.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }

        for round in 16..64 {
            let earlier = schedule[round - 15];
            let later = schedule[round - 2];
            let sigma_zero = earlier.rotate_right(7) ^ earlier.rotate_right(18) ^ (earlier >> 3);
            let sigma_one = later.rotate_right(17) ^ later.rotate_right(19) ^ (later >> 10);
            schedule[round] = schedule[round - 16]
                .wrapping_add(sigma_zero)
                .wrapping_add(schedule[round - 7])
                .wrapping_add(sigma_one);
        }

        let [
            mut first,
            mut second,
            mut third,
            mut fourth,
            mut fifth,
            mut sixth,
            mut seventh,
            mut eighth,
        ] = *state;

        for (word, constant) in schedule.into_iter().zip(ROUND_CONSTANTS) {
            let sigma_one = fifth.rotate_right(6) ^ fifth.rotate_right(11) ^ fifth.rotate_right(25);
            let choice = (fifth & sixth) ^ (!fifth & seventh);
            let first_sum = eighth
                .wrapping_add(sigma_one)
                .wrapping_add(choice)
                .wrapping_add(constant)
                .wrapping_add(word);
            let sigma_zero =
                first.rotate_right(2) ^ first.rotate_right(13) ^ first.rotate_right(22);
            let majority = (first & second) ^ (first & third) ^ (second & third);
            let second_sum = sigma_zero.wrapping_add(majority);
            eighth = seventh;
            seventh = sixth;
            sixth = fifth;
            fifth = fourth.wrapping_add(first_sum);
            fourth = third;
            third = second;
            second = first;
            first = first_sum.wrapping_add(second_sum);
        }

        for (destination, word) in state
            .iter_mut()
            .zip([first, second, third, fourth, fifth, sixth, seventh, eighth])
        {
            *destination = destination.wrapping_add(word);
        }
    }
}

/// Compresses complete blocks with x86 SHA extensions.
///
/// # Safety
/// The executing CPU must support both `sha` and `sse4.1`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1")]
unsafe fn sha_ni(state: &mut [u32; 8], blocks: &[[u8; 64]]) {
    use std::arch::x86_64::{
        _mm_add_epi32, _mm_blend_epi16, _mm_loadu_si128, _mm_or_si128, _mm_set_epi32,
        _mm_setzero_si128, _mm_sha256msg1_epu32, _mm_sha256msg2_epu32, _mm_sha256rnds2_epu32,
        _mm_shuffle_epi32, _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128,
    };

    // SAFETY: the caller establishes sha/sse4.1. State has eight initialized u32s;
    // blocks have exactly 64 bytes each and constants have 64 u32s. All vector
    // accesses below span four elements within those arrays and permit unaligned
    // pointers. The exclusive state borrow does not overlap either input.
    unsafe {
        let initial_first = _mm_shuffle_epi32::<0xb1>(_mm_loadu_si128(state.as_ptr().cast()));
        let initial_second =
            _mm_shuffle_epi32::<0x1b>(_mm_loadu_si128(state.as_ptr().add(4).cast()));
        // Low-to-high lanes: [F,E,B,A] and [H,G,D,C], as SHA256RNDS2 requires.
        let mut first = _mm_or_si128(
            _mm_slli_si128::<8>(initial_first),
            _mm_srli_si128::<8>(initial_second),
        );
        let mut second = _mm_blend_epi16::<0xf0>(initial_second, initial_first);

        for block in blocks {
            let saved_first = first;
            let saved_second = second;
            let mut messages = [_mm_setzero_si128(); 4];

            for (message, bytes) in messages.iter_mut().zip(block.as_chunks::<16>().0) {
                let words = bytes.as_chunks::<4>().0;
                *message = _mm_set_epi32(
                    u32::from_be_bytes(words[3]) as i32,
                    u32::from_be_bytes(words[2]) as i32,
                    u32::from_be_bytes(words[1]) as i32,
                    u32::from_be_bytes(words[0]) as i32,
                );
            }

            for group in 0..16 {
                let slot = group % 4;

                if group >= 4 {
                    let partial = _mm_sha256msg1_epu32(messages[slot], messages[(slot + 1) % 4]);
                    let middle = _mm_or_si128(
                        _mm_srli_si128::<4>(messages[(slot + 2) % 4]),
                        _mm_slli_si128::<12>(messages[(slot + 3) % 4]),
                    );
                    messages[slot] = _mm_sha256msg2_epu32(
                        _mm_add_epi32(partial, middle),
                        messages[(slot + 3) % 4],
                    );
                }

                let constants = _mm_loadu_si128(ROUND_CONSTANTS.as_ptr().add(group * 4).cast());
                let rounds = _mm_add_epi32(messages[slot], constants);
                second = _mm_sha256rnds2_epu32(second, first, rounds);
                first = _mm_sha256rnds2_epu32(first, second, _mm_shuffle_epi32::<0x0e>(rounds));
            }

            first = _mm_add_epi32(first, saved_first);
            second = _mm_add_epi32(second, saved_second);
        }

        let reordered = _mm_shuffle_epi32::<0x1b>(first);
        second = _mm_shuffle_epi32::<0xb1>(second);
        let output_first = _mm_blend_epi16::<0xf0>(reordered, second);
        let output_second =
            _mm_or_si128(_mm_srli_si128::<8>(reordered), _mm_slli_si128::<8>(second));
        _mm_storeu_si128(state.as_mut_ptr().cast(), output_first);
        _mm_storeu_si128(state.as_mut_ptr().add(4).cast(), output_second);
    }
}
