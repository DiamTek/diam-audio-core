use core::f64::consts::PI;
use zeroize::Zeroize;

/// Sub-audible Butterworth HPF cutoff frequency (Hz) from `docs/ARCHITECTURE.md` Section 5.1.1.
pub const HPF_CUTOFF_HZ: f64 = 20.0;

/// Ultrasonic Butterworth LPF cutoff frequency (Hz) from `docs/ARCHITECTURE.md` Section 5.1.2.
pub const LPF_CUTOFF_HZ: f64 = 20_000.0;

/// Internal native processing sample rate (Hz).
pub const NATIVE_SAMPLE_RATE_HZ: f64 = 48_000.0;

/// Exact 8th-order Butterworth pole Q factors for `k = 0, 1, 2, 3` (`docs/ARCHITECTURE.md` Section 5.1.2).
pub const BUTTERWORTH_8TH_Q: [f64; 4] = [
    0.509_795_58,
    0.601_344_89,
    0.899_976_22,
    2.562_915_45,
];

/// Direct Form II Transposed (DF2T) biquad IIR filter section.
///
/// Internal coefficients and delay states use `f64` so the 20 Hz / 48 kHz
/// sub-audible high-pass filter avoids pole-zero coefficient quantization error
/// while processing `f32` audio buffers with zero heap allocations.
#[derive(Debug, Clone)]
pub struct BiquadSection {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
    pub z1: f64,
    pub z2: f64,
}

impl BiquadSection {
    /// Constructs a DF2T biquad section from normalized coefficients (`a0 = 1.0`).
    #[inline]
    pub const fn from_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Designs a 2nd-order Butterworth high-pass biquad using the bilinear
    /// transform equations from `docs/ARCHITECTURE.md` Section 5.1.1.
    pub fn butterworth_hpf(fc_hz: f64, fs_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;

        let b0 = (1.0 + cos_w0) / (2.0 * a0);
        let b1 = -(1.0 + cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self::from_coeffs(b0, b1, b2, a1, a2)
    }

    /// Designs a 2nd-order Butterworth low-pass biquad using the bilinear
    /// transform with quality factor `q`.
    pub fn butterworth_lpf(fc_hz: f64, fs_hz: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc_hz / fs_hz;
        let cos_w0 = libm::cos(w0);
        let sin_w0 = libm::sin(w0);
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;

        let b0 = (1.0 - cos_w0) / (2.0 * a0);
        let b1 = (1.0 - cos_w0) / a0;
        let b2 = b0;
        let a1 = (-2.0 * cos_w0) / a0;
        let a2 = (1.0 - alpha) / a0;

        Self::from_coeffs(b0, b1, b2, a1, a2)
    }

    /// Designs a digital biquad from an analog second-order section
    /// `H(s) = gain * (s^2 + wz^2) / (s^2 + c1*s + c0)` pre-warped by `omega_p`
    /// via bilinear substitution `s_analog = (1 / omega_p) * (1 - z^-1) / (1 + z^-1)`.
    fn from_analog_sos(omega_p: f64, wz_sq: f64, c1: f64, c0: f64, dc_gain: f64) -> Self {
        // With s = (1 / omega_p) * (1 - z^-1) / (1 + z^-1), equivalently scale poles/zeros by omega_p:
        // H(z) = dc_gain * (c0 / wz_sq) * (s_hat^2 + wp_z_sq) / (s_hat^2 + c1_p*s_hat + c0_p)
        // where s_hat = (1 - z^-1) / (1 + z^-1).
        let wp_z_sq = wz_sq * omega_p * omega_p;
        let c1_p = c1 * omega_p;
        let c0_p = c0 * omega_p * omega_p;

        let num_scale = dc_gain * (c0_p / wp_z_sq);

        let nb0 = num_scale * (1.0 + wp_z_sq);
        let nb1 = num_scale * (2.0 * (wp_z_sq - 1.0));
        let nb2 = nb0;

        let a0 = 1.0 + c1_p + c0_p;
        let a1 = (2.0 * (c0_p - 1.0)) / a0;
        let a2 = (1.0 - c1_p + c0_p) / a0;

        Self::from_coeffs(nb0 / a0, nb1 / a0, nb2 / a0, a1, a2)
    }

    /// Processes a single sample through Direct Form II Transposed equations.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let xf = x as f64;
        let y = self.b0 * xf + self.z1;
        self.z1 = self.b1 * xf - self.a1 * y + self.z2;
        self.z2 = self.b2 * xf - self.a2 * y;
        y as f32
    }

    /// Processes a slice of samples in-place with zero heap allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            *s = self.process_sample(*s);
        }
    }

    /// Scrubs filter delay states `z1` and `z2` via `zeroize`.
    #[inline]
    pub fn reset(&mut self) {
        self.z1.zeroize();
        self.z2.zeroize();
    }
}

impl Zeroize for BiquadSection {
    #[inline]
    fn zeroize(&mut self) {
        self.z1.zeroize();
        self.z2.zeroize();
    }
}

impl Drop for BiquadSection {
    #[inline]
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Complex number helper (`no_std`, zero dependencies) for elliptic filter synthesis.
#[derive(Clone, Copy)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    fn cos(self) -> Self {
        Self::new(
            libm::cos(self.re) * libm::cosh(self.im),
            -libm::sin(self.re) * libm::sinh(self.im),
        )
    }

    /// Principal complex square root.
    fn sqrt(self) -> Self {
        let r = libm::hypot(self.re, self.im);
        if r == 0.0 {
            return Self::new(0.0, 0.0);
        }
        if self.re >= 0.0 {
            let re = libm::sqrt(0.5 * (r + self.re));
            let im = self.im / (2.0 * re);
            Self::new(re, im)
        } else {
            let im_abs = libm::sqrt(0.5 * (r - self.re));
            let im = if self.im >= 0.0 { im_abs } else { -im_abs };
            let re = self.im / (2.0 * im);
            Self::new(re, im)
        }
    }

    /// Principal complex `acos(z)` used by Orfanidis' Landen elliptic inverse.
    fn acos(self) -> Self {
        // acos(z) = -i * ln(z + i * sqrt(1 - z^2))
        let one = Self::new(1.0, 0.0);
        let i = Self::new(0.0, 1.0);
        let sq = one.sub(self.mul(self)).sqrt();
        let arg = self.add(i.mul(sq));
        let mag = libm::hypot(arg.re, arg.im);
        let phase = libm::atan2(arg.im, arg.re);
        // -i * (ln(mag) + i * phase) = phase - i * ln(mag)
        Self::new(phase, -libm::log(mag))
    }
}

/// Evaluates `cd(u * K(k), k)` and `sn(u * K(k), k)` via descending/ascending Landen
/// recurrence (Orfanidis, *Lecture Notes on Elliptic Filter Design*).
fn elliptic_cd_complex(u: C64, k: f64) -> C64 {
    let mut ks = [0.0_f64; 16];
    let mut len = 0usize;
    let mut ki = k;
    while len < 16 {
        ks[len] = ki;
        len += 1;
        if ki < 1.0e-15 {
            break;
        }
        let kp = libm::sqrt(1.0 - ki * ki);
        ki = (1.0 - kp) / (1.0 + kp);
    }

    // At the limit k -> 0, cd(u * pi/2, 0) = cos(u * pi/2)
    let mut w = u.scale(PI * 0.5).cos();
    let one = C64::new(1.0, 0.0);
    for idx in (0..len.saturating_sub(1)).rev() {
        let k_next = ks[idx + 1];
        let num = w.scale(1.0 + k_next);
        let den = one.add(w.mul(w).scale(k_next));
        w = num.div(den);
    }
    w
}

/// Evaluates normalized inverse elliptic `u = (1/K) * asn(w, k)` via descending Landen recurrence.
fn elliptic_asn_norm(w_in: C64, k: f64) -> C64 {
    let mut ks = [0.0_f64; 16];
    let mut len = 0usize;
    let mut ki = k;
    let mut w = w_in;
    let one = C64::new(1.0, 0.0);

    while len < 16 {
        ks[len] = ki;
        len += 1;
        if ki < 1.0e-15 {
            break;
        }
        let kp = libm::sqrt(1.0 - ki * ki);
        let k_next = (1.0 - kp) / (1.0 + kp);
        let rad = one.sub(w.mul(w).scale(ki * ki)).sqrt();
        w = w.scale(2.0).div(one.add(rad).scale(1.0 + k_next));
        ki = k_next;
    }
    // 1 - u = (2/pi) * acos(w) => u = 1 - (2/pi) * acos(w)
    one.sub(w.acos().scale(2.0 / PI))
}

/// Designs 4 cascaded biquads implementing an 8th-order Elliptic (Cauer) LPF
/// with `< 0.02 dB` passband ripple up to `fp_hz` and `> 75 dB` stopband attenuation
/// at `>= fs_edge_hz` for `sample_rate_hz = 48_000`.
fn design_elliptic_8th_lpf(fp_hz: f64, fs_edge_hz: f64, sample_rate_hz: f64) -> [BiquadSection; 4] {
    const N: usize = 8;
    let gp = libm::pow(10.0, -0.01 / 20.0); // 0.01 dB passband ripple
    let ep = libm::sqrt(1.0 / (gp * gp) - 1.0);

    let wp = libm::tan(PI * fp_hz / sample_rate_hz);
    let ws = libm::tan(PI * fs_edge_hz / sample_rate_hz);
    let k = wp / ws;

    // Compute nome q(k) -> q1 = q^N -> stopband ripple k1
    let kp = libm::sqrt(1.0 - k * k);
    let l = 0.5 * (1.0 - libm::sqrt(kp)) / (1.0 + libm::sqrt(kp));
    let l2 = l * l;
    let l4 = l2 * l2;
    let q = l + 2.0 * l4 * l + 15.0 * l4 * l4 * l;
    let q1 = libm::pow(q, N as f64);
    let k1 = 4.0 * libm::sqrt(q1)
        * libm::pow((1.0 + q1 * q1) / (1.0 + 2.0 * q1), 2.0);

    // Compute v0 = -j * asn(j / ep, k1) / N
    let j_over_ep = C64::new(0.0, 1.0 / ep);
    let asn = elliptic_asn_norm(j_over_ep, k1);
    let v0 = C64::new(asn.im / (N as f64), -asn.re / (N as f64)); // -j * asn / N

    // Distribute the even-order DC passband gain factor gp across the 4 sections
    let per_sec_dc_gain = libm::pow(gp, 0.25);

    core::array::from_fn(|i| {
        let ui = (2 * i + 1) as f64 / (N as f64);
        // Zero frequency: zeta_i = cd(ui * K, k), wz_i = 1 / (k * zeta_i)
        let zeta = elliptic_cd_complex(C64::new(ui, 0.0), k).re;
        let wz = 1.0 / (k * zeta);
        let wz_sq = wz * wz;

        // Pole: sp_i = j * cd((ui - j * v0) * K, k)
        let u_complex = C64::new(ui, -v0.re);
        let cd_p = elliptic_cd_complex(u_complex, k);
        let sp = C64::new(-cd_p.im, cd_p.re); // j * cd_p

        // Ensure left-half-plane pole: c1 = -2 * Re(sp) > 0, c0 = |sp|^2
        let c1 = -2.0 * sp.re;
        let c0 = sp.norm_sq();
        BiquadSection::from_analog_sos(wp, wz_sq, c1, c0, per_sec_dc_gain)
    })
}

/// Stage 1 anti-fingerprinting brickwall filter chain (`48,000 Hz` native):
/// - Sub-audible 2nd-order Butterworth HPF (`20.0 Hz`, `Q = 1/sqrt(2)`)
/// - Ultrasonic 8th-order LPF (`4` cascaded DF2T biquad sections)
#[derive(Debug, Clone)]
pub struct AntiFingerprintFilterChain {
    hpf: BiquadSection,
    lpf: [BiquadSection; 4],
}

impl AntiFingerprintFilterChain {
    /// Creates the exact `docs/ARCHITECTURE.md` Section 5.1.1 & 5.1.2 filter chain:
    /// - 2nd-order Butterworth HPF at `20.0 Hz`, `Q = 1 / sqrt(2)`
    /// - 8th-order Butterworth LPF at `20,000.0 Hz` using `BUTTERWORTH_8TH_Q`
    pub fn new() -> Self {
        Self::with_sample_rate(NATIVE_SAMPLE_RATE_HZ)
    }

    /// Creates the exact `docs/ARCHITECTURE.md` Section 5.1.1 & 5.1.2 filter chain at an
    /// explicit sample rate (intended for `48,000.0 Hz` native processing).
    pub fn with_sample_rate(fs_hz: f64) -> Self {
        let q_hpf = 1.0 / libm::sqrt(2.0);
        let hpf = BiquadSection::butterworth_hpf(HPF_CUTOFF_HZ, fs_hz, q_hpf);
        let lpf = [
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[0]),
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[1]),
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[2]),
            BiquadSection::butterworth_lpf(LPF_CUTOFF_HZ, fs_hz, BUTTERWORTH_8TH_Q[3]),
        ];
        Self { hpf, lpf }
    }

    /// Creates an 8th-order Elliptic (Cauer) ultrasonic brickwall variant with the
    /// same 20 Hz Butterworth HPF and 4 DF2T biquad LPF sections achieving `< 0.05 dB`
    /// passband ripple up to `19.5 kHz` and `> 65 dB` attenuation at `>= 21.5 kHz`.
    pub fn new_brickwall_elliptic() -> Self {
        let q_hpf = 1.0 / libm::sqrt(2.0);
        let hpf = BiquadSection::butterworth_hpf(HPF_CUTOFF_HZ, NATIVE_SAMPLE_RATE_HZ, q_hpf);
        let lpf = design_elliptic_8th_lpf(19_500.0, 21_500.0, NATIVE_SAMPLE_RATE_HZ);
        Self { hpf, lpf }
    }

    /// Processes a single audio sample through the HPF + 4-stage LPF cascade.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mut y = self.hpf.process_sample(x);
        y = self.lpf[0].process_sample(y);
        y = self.lpf[1].process_sample(y);
        y = self.lpf[2].process_sample(y);
        self.lpf[3].process_sample(y)
    }

    /// Processes a frame in-place with zero heap allocations.
    #[inline]
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        self.hpf.process_in_place(samples);
        for sec in self.lpf.iter_mut() {
            sec.process_in_place(samples);
        }
    }

    /// Resets and zeroizes all biquad filter delay states.
    #[inline]
    pub fn reset(&mut self) {
        self.hpf.reset();
        for sec in self.lpf.iter_mut() {
            sec.reset();
        }
    }
}

impl Default for AntiFingerprintFilterChain {
    fn default() -> Self {
        Self::new()
    }
}

impl Zeroize for AntiFingerprintFilterChain {
    #[inline]
    fn zeroize(&mut self) {
        self.hpf.zeroize();
        for sec in self.lpf.iter_mut() {
            sec.zeroize();
        }
    }
}