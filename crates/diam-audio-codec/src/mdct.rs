use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use zeroize::Zeroize;

use crate::CodecError;

#[inline]
fn zeroize_complex_slice(buf: &mut [Complex32]) {
    for c in buf.iter_mut() {
        c.re.zeroize();
        c.im.zeroize();
    }
}

/// Pre-planned FFT-backed MDCT / IMDCT processor with Vorbis windowing and
/// 50% overlap-add state (`N = 480` for 10 ms or `N = 960` for 20 ms at 48 kHz).
///
/// Uses an exact `N/2`-point complex FFT Type-IV DCT rotation so `forward()` and
/// `inverse()` execute in `O(N log N)` with zero heap allocations.
pub struct MdctProcessor {
    n: usize,
    m: usize,
    inv_half_n: f32,
    fft: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    pre_twiddle: Vec<Complex32>,
    post_twiddle: Vec<Complex32>,
    fft_buf: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    dct_buf: Vec<f32>,
    time_buf: Vec<f32>,
    prev_in: Vec<f32>,
    prev_overlap: Vec<f32>,
}

impl MdctProcessor {
    /// Creates a new `MdctProcessor` for `frame_size` (`N`, must be `>= 4` and divisible by `4`).
    pub fn new(frame_size: usize) -> Result<Self, CodecError> {
        if frame_size < 4 || frame_size % 4 != 0 {
            return Err(CodecError::InvalidConfig);
        }

        let n = frame_size;
        let m = n / 2;
        let n_f64 = n as f64;

        let mut window = Vec::with_capacity(2 * n);
        for i in 0..(2 * n) {
            let s = libm::sin(PI * (i as f64 + 0.5) / (2.0 * n_f64));
            let w = libm::sin(0.5 * PI * s * s);
            window.push(w as f32);
        }

        let mut pre_twiddle = Vec::with_capacity(m);
        let mut post_twiddle = Vec::with_capacity(m);
        for k in 0..m {
            let pre_angle = -PI * (k as f64) / n_f64;
            pre_twiddle.push(Complex32::new(
                libm::cos(pre_angle) as f32,
                libm::sin(pre_angle) as f32,
            ));

            let post_angle = -PI * (k as f64 + 0.25) / n_f64;
            post_twiddle.push(Complex32::new(
                libm::cos(post_angle) as f32,
                libm::sin(post_angle) as f32,
            ));
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(m);
        let scratch_len = fft.get_inplace_scratch_len();

        Ok(Self {
            n,
            m,
            inv_half_n: 2.0_f32 / (n as f32),
            fft,
            window,
            pre_twiddle,
            post_twiddle,
            fft_buf: vec![Complex32::new(0.0, 0.0); m],
            fft_scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            dct_buf: vec![0.0_f32; n],
            time_buf: vec![0.0_f32; 2 * n],
            prev_in: vec![0.0_f32; n],
            prev_overlap: vec![0.0_f32; n],
        })
    }

    /// Returns the frame size `N` (`480` or `960`).
    #[inline]
    pub const fn frame_size(&self) -> usize {
        self.n
    }

    /// Computes forward Vorbis-windowed MDCT of `[prev_in, in_frame]` into `out_mdct`.
    ///
    /// Performs zero heap allocations and scrubs internal temporary buffers before returning.
    pub fn forward(&mut self, in_frame: &[f32], out_mdct: &mut [f32]) -> Result<(), CodecError> {
        let n = self.n;
        let m = self.m;
        if in_frame.len() != n || out_mdct.len() != n {
            return Err(CodecError::BufferTooSmall);
        }

        self.time_buf[..n].copy_from_slice(&self.prev_in);
        self.time_buf[n..2 * n].copy_from_slice(in_frame);
        self.prev_in.copy_from_slice(in_frame);

        for (t, &w) in self.time_buf.iter_mut().zip(self.window.iter()) {
            *t *= w;
        }

        for j in 0..m {
            self.dct_buf[j] = -self.time_buf[3 * m - 1 - j] - self.time_buf[3 * m + j];
            self.dct_buf[m + j] = self.time_buf[j] - self.time_buf[n - 1 - j];
        }

        for k in 0..m {
            let z = Complex32::new(self.dct_buf[2 * k], self.dct_buf[n - 1 - 2 * k]);
            self.fft_buf[k] = z * self.pre_twiddle[k];
        }

        self.fft
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        for q in 0..m {
            let y = self.fft_buf[q] * self.post_twiddle[q];
            out_mdct[2 * q] = y.re;
            out_mdct[n - 1 - 2 * q] = -y.im;
        }

        self.scrub_scratch();
        Ok(())
    }

    /// Computes inverse Vorbis-windowed IMDCT of `in_mdct` and applies 50% overlap-add
    /// into `out_frame`.
    ///
    /// Performs zero heap allocations and scrubs internal temporary buffers before returning.
    pub fn inverse(&mut self, in_mdct: &[f32], out_frame: &mut [f32]) -> Result<(), CodecError> {
        let n = self.n;
        let m = self.m;
        if in_mdct.len() != n || out_frame.len() != n {
            return Err(CodecError::BufferTooSmall);
        }

        for k in 0..m {
            let z = Complex32::new(in_mdct[2 * k], in_mdct[n - 1 - 2 * k]);
            self.fft_buf[k] = z * self.pre_twiddle[k];
        }

        self.fft
            .process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);

        let scale = self.inv_half_n;
        for q in 0..m {
            let y = self.fft_buf[q] * self.post_twiddle[q];
            self.dct_buf[2 * q] = y.re * scale;
            self.dct_buf[n - 1 - 2 * q] = -y.im * scale;
        }

        for j in 0..m {
            let u_hi = self.dct_buf[m + j];
            let u_lo = self.dct_buf[j];
            let u_lo_rev = self.dct_buf[m - 1 - j];
            self.time_buf[j] = u_hi;
            self.time_buf[n - 1 - j] = -u_hi;
            self.time_buf[n + j] = -u_lo_rev;
            self.time_buf[3 * m + j] = -u_lo;
        }

        for (t, &w) in self.time_buf.iter_mut().zip(self.window.iter()) {
            *t *= w;
        }

        for i in 0..n {
            out_frame[i] = self.prev_overlap[i] + self.time_buf[i];
        }
        self.prev_overlap.copy_from_slice(&self.time_buf[n..2 * n]);

        self.scrub_scratch();
        Ok(())
    }

    #[inline]
    fn scrub_scratch(&mut self) {
        zeroize_complex_slice(&mut self.fft_buf);
        zeroize_complex_slice(&mut self.fft_scratch);
        self.dct_buf.as_mut_slice().zeroize();
        self.time_buf.as_mut_slice().zeroize();
    }

    /// Resets overlap buffers and scrubs all scratchpads without reallocating.
    pub fn reset(&mut self) {
        self.prev_in.as_mut_slice().zeroize();
        self.prev_overlap.as_mut_slice().zeroize();
        self.scrub_scratch();
    }
}

impl Zeroize for MdctProcessor {
    fn zeroize(&mut self) {
        self.reset();
    }
}

impl Drop for MdctProcessor {
    fn drop(&mut self) {
        self.zeroize();
    }
}