use zeroize::Zeroize;

/// `-126.0 dBFS` linear amplitude scaling factor (`10^(-126.0 / 20.0)`).
pub const TPDF_DITHER_SCALE: f32 = 5.011_87e-7_f32;

/// Fallback SplitMix64 seed constant used only if a caller supplies an all-zero
/// `Xoshiro256**` state, preventing the LFSR all-zero lockup state.
const DEFAULT_SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic, `#![no_std]`, zero-allocation `Xoshiro256**` PRNG.
#[derive(Debug, Clone)]
pub struct Xoshiro256StarStar {
    s: [u64; 4],
}

impl Xoshiro256StarStar {
    /// Creates a new `Xoshiro256**` generator from a 256-bit seed.
    ///
    /// If `seed` is all zeros, expands `DEFAULT_SEED_MIX` via SplitMix64 so the
    /// generator never enters the invalid all-zero state.
    pub fn new(seed: [u64; 4]) -> Self {
        if seed == [0, 0, 0, 0] {
            return Self::from_u64(DEFAULT_SEED_MIX);
        }
        Self { s: seed }
    }

    /// Expands a 64-bit seed into a non-zero 256-bit state via SplitMix64.
    pub fn from_u64(seed: u64) -> Self {
        let mut sm = if seed == 0 { DEFAULT_SEED_MIX } else { seed };
        let s = [
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ];
        Self { s }
    }

    /// Generates the next uniform `u64` output.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Generates a uniform `f32` in `[-0.5, 0.5)`.
    #[inline]
    pub fn next_uniform_half(&mut self) -> f32 {
        // Upper 24 bits fit exactly in IEEE 754 binary32 significand.
        const INV_2_POW_24: f32 = 1.0_f32 / 16_777_216.0_f32;
        let bits24 = (self.next_u64() >> 40) as f32;
        bits24 * INV_2_POW_24 - 0.5_f32
    }
}

impl Zeroize for Xoshiro256StarStar {
    #[inline]
    fn zeroize(&mut self) {
        self.s.zeroize();
    }
}

impl Drop for Xoshiro256StarStar {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Stage 1 Triangular Probability Density Function (TPDF) anti-fingerprinting
/// micro-dither at `-126.0 dBFS` (`docs/ARCHITECTURE.md` Section 5.1.3).
#[derive(Debug, Clone)]
pub struct TpdfDither {
    rng: Xoshiro256StarStar,
    initial_seed: [u64; 4],
}

impl TpdfDither {
    /// Creates a new `TpdfDither` seeded with a 256-bit OS CSPRNG or deterministic seed.
    pub fn new(seed: [u64; 4]) -> Self {
        let rng = Xoshiro256StarStar::new(seed);
        let initial_seed = rng.s;
        Self { rng, initial_seed }
    }

    /// Creates a new `TpdfDither` expanded from a single `u64` seed via SplitMix64.
    pub fn from_u64_seed(seed: u64) -> Self {
        let rng = Xoshiro256StarStar::from_u64(seed);
        let initial_seed = rng.s;
        Self { rng, initial_seed }
    }

    /// Generates the next TPDF dither sample `d[n] = (u1 + u2) * 5.01187e-7`
    /// where `u1, u2` are independent uniform samples in `[-0.5, 0.5)`.
    #[inline]
    pub fn next_dither_sample(&mut self) -> f32 {
        let u1 = self.rng.next_uniform_half();
        let u2 = self.rng.next_uniform_half();
        (u1 + u2) * TPDF_DITHER_SCALE
    }

    /// Adds TPDF micro-dither to a single sample.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        x + self.next_dither_sample()
    }

    /// Adds TPDF micro-dither in-place across a frame with zero allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s += self.next_dither_sample();
        }
    }

    /// Resets the PRNG state back to its initial seed without allocating.
    #[inline]
    pub fn reset(&mut self) {
        self.rng.s = self.initial_seed;
    }
}

impl Zeroize for TpdfDither {
    #[inline]
    fn zeroize(&mut self) {
        self.rng.zeroize();
        self.initial_seed.zeroize();
    }
}

impl Drop for TpdfDither {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}
