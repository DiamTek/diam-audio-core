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

struct MdctKernel<'a> {
    fft: &'a dyn Fft<f32>,
    dct_buf: &'a mut [f32],
    fft_buf: &'a mut [Complex32],
    fft_scratch: &'a mut [Complex32],
    pre_twiddle: &'a [Complex32],
    post_twiddle: &'a [Complex32],
    n: usize,
    scale: f32,
}

#[inline]
fn mdct_core_forward(
    kernel: MdctKernel<'_>,
    time_buf: &[f32],
    out_mdct: &mut [f32],
    stride: usize,
    offset: usize,
) {
    let n = kernel.n;
    let m = n / 2;
    for j in 0..m {
        kernel.dct_buf[j] = -time_buf[3 * m - 1 - j] - time_buf[3 * m + j];
        kernel.dct_buf[m + j] = time_buf[j] - time_buf[n - 1 - j];
    }

    for k in 0..m {
        let z = Complex32::new(kernel.dct_buf[2 * k], kernel.dct_buf[n - 1 - 2 * k]);
        kernel.fft_buf[k] = z * kernel.pre_twiddle[k];
    }

    kernel
        .fft
        .process_with_scratch(kernel.fft_buf, kernel.fft_scratch);

    for q in 0..m {
        let y = kernel.fft_buf[q] * kernel.post_twiddle[q];
        out_mdct[(2 * q) * stride + offset] = y.re * kernel.scale;
        out_mdct[(n - 1 - 2 * q) * stride + offset] = -y.im * kernel.scale;
    }
}

#[inline]
fn mdct_core_inverse(
    kernel: MdctKernel<'_>,
    in_mdct: &[f32],
    stride: usize,
    offset: usize,
    window: &[f32],
    time_buf: &mut [f32],
) {
    let n = kernel.n;
    let m = n / 2;
    for k in 0..m {
        let z = Complex32::new(
            in_mdct[(2 * k) * stride + offset],
            in_mdct[(n - 1 - 2 * k) * stride + offset],
        );
        kernel.fft_buf[k] = z * kernel.pre_twiddle[k];
    }

    kernel
        .fft
        .process_with_scratch(kernel.fft_buf, kernel.fft_scratch);

    for q in 0..m {
        let y = kernel.fft_buf[q] * kernel.post_twiddle[q];
        kernel.dct_buf[2 * q] = y.re * kernel.scale;
        kernel.dct_buf[n - 1 - 2 * q] = -y.im * kernel.scale;
    }

    for j in 0..m {
        let u_hi = kernel.dct_buf[m + j];
        let u_lo = kernel.dct_buf[j];
        let u_lo_rev = kernel.dct_buf[m - 1 - j];
        time_buf[j] = u_hi;
        time_buf[n - 1 - j] = -u_hi;
        time_buf[n + j] = -u_lo_rev;
        time_buf[3 * m + j] = -u_lo;
    }

    for (t, &w) in time_buf.iter_mut().zip(window.iter()) {
        *t *= w;
    }
}

fn build_twiddles(m: usize, n: usize) -> (Vec<Complex32>, Vec<Complex32>) {
    let n_f64 = n as f64;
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
    (pre_twiddle, post_twiddle)
}

/// Pre-planned FFT-backed MDCT / IMDCT processor with orthonormal Vorbis windowing,
/// short-block transient switching (`M = 2` for 10 ms, `M = 4` for 20 ms), and
/// exact TDAC 50%/240-sample overlap-add state (`N = 480` or `N = 960` at 48 kHz).
///
/// Uses an exact `N/2`-point complex FFT Type-IV DCT rotation so `forward()` and
/// `inverse()` (both long and short) execute in `O(N log N)` with zero heap allocations.
pub struct MdctProcessor {
    n: usize,
    n_short: usize,
    num_short: usize,
    half_pad: usize,
    scale: f32,
    scale_short: f32,
    fft: Arc<dyn Fft<f32>>,
    fft_short: Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    short_window: Vec<f32>,
    pre_twiddle: Vec<Complex32>,
    post_twiddle: Vec<Complex32>,
    pre_twiddle_short: Vec<Complex32>,
    post_twiddle_short: Vec<Complex32>,
    fft_buf: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
    fft_buf_short: Vec<Complex32>,
    fft_scratch_short: Vec<Complex32>,
    dct_buf: Vec<f32>,
    dct_buf_short: Vec<f32>,
    time_buf: Vec<f32>,
    time_buf_short: Vec<f32>,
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

        let (n_short, num_short, half_pad) = if n >= 240 && n % 240 == 0 {
            (240usize, n / 240, (n - 240) / 2)
        } else {
            (n, 1usize, 0usize)
        };
        let m_short = n_short / 2;

        let mut short_window = Vec::with_capacity(2 * n_short);
        for i in 0..(2 * n_short) {
            let s = libm::sin(PI * (i as f64 + 0.5) / (2.0 * n_short as f64));
            let w = libm::sin(0.5 * PI * s * s);
            short_window.push(w as f32);
        }

        let mut window = vec![0.0_f32; 2 * n];
        if num_short == 1 && half_pad == 0 {
            window.copy_from_slice(&short_window);
        } else {
            for i in 0..n_short {
                window[half_pad + i] = short_window[i];
                window[2 * n - half_pad - n_short + i] = short_window[n_short + i];
            }
            for v in window[half_pad + n_short..2 * n - half_pad - n_short].iter_mut() {
                *v = 1.0_f32;
            }
        }

        let (pre_twiddle, post_twiddle) = build_twiddles(m, n);
        let (pre_twiddle_short, post_twiddle_short) = build_twiddles(m_short, n_short);

        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(m);
        let fft_short = planner.plan_fft_forward(m_short);
        let scratch_len = fft.get_inplace_scratch_len();
        let scratch_short_len = fft_short.get_inplace_scratch_len();

        Ok(Self {
            n,
            n_short,
            num_short,
            half_pad,
            scale: libm::sqrt(2.0 / (n as f64)) as f32,
            scale_short: libm::sqrt(2.0 / (n_short as f64)) as f32,
            fft,
            fft_short,
            window,
            short_window,
            pre_twiddle,
            post_twiddle,
            pre_twiddle_short,
            post_twiddle_short,
            fft_buf: vec![Complex32::new(0.0, 0.0); m],
            fft_scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            fft_buf_short: vec![Complex32::new(0.0, 0.0); m_short],
            fft_scratch_short: vec![Complex32::new(0.0, 0.0); scratch_short_len],
            dct_buf: vec![0.0_f32; n],
            dct_buf_short: vec![0.0_f32; n_short],
            time_buf: vec![0.0_f32; 2 * n],
            time_buf_short: vec![0.0_f32; 2 * n_short],
            prev_in: vec![0.0_f32; n],
            prev_overlap: vec![0.0_f32; n],
        })
    }

    /// Returns the frame size `N` (`480` or `960`).
    #[inline]
    pub const fn frame_size(&self) -> usize {
        self.n
    }

    /// Returns the number of short blocks per frame (`2` for 10 ms, `4` for 20 ms).
    #[inline]
    pub const fn num_short_blocks(&self) -> usize {
        self.num_short
    }

    /// Computes forward orthonormal Vorbis-windowed long-block MDCT of `[prev_in, in_frame]`
    /// into `out_mdct`.
    ///
    /// Performs zero heap allocations and scrubs internal temporary buffers before returning.
    pub fn forward(&mut self, in_frame: &[f32], out_mdct: &mut [f32]) -> Result<(), CodecError> {
        let n = self.n;
        if in_frame.len() != n || out_mdct.len() != n {
            return Err(CodecError::BufferTooSmall);
        }

        self.time_buf[..n].copy_from_slice(&self.prev_in);
        self.time_buf[n..2 * n].copy_from_slice(in_frame);
        self.prev_in.copy_from_slice(in_frame);

        for (t, &w) in self.time_buf.iter_mut().zip(self.window.iter()) {
            *t *= w;
        }

        mdct_core_forward(
            MdctKernel {
                fft: self.fft.as_ref(),
                dct_buf: &mut self.dct_buf,
                fft_buf: &mut self.fft_buf,
                fft_scratch: &mut self.fft_scratch,
                pre_twiddle: &self.pre_twiddle,
                post_twiddle: &self.post_twiddle,
                n,
                scale: self.scale,
            },
            &self.time_buf,
            out_mdct,
            1,
            0,
        );

        self.scrub_scratch();
        Ok(())
    }

    /// Computes `M` short-block orthonormal MDCTs (`M = 2` for 10 ms, `M = 4` for 20 ms)
    /// interleaved by frequency bin into `out_mdct[k * M + b]`.
    ///
    /// Maintains exact TDAC alignment with long blocks and performs zero heap allocations.
    pub fn forward_short(
        &mut self,
        in_frame: &[f32],
        out_mdct: &mut [f32],
    ) -> Result<(), CodecError> {
        let n = self.n;
        if in_frame.len() != n || out_mdct.len() != n {
            return Err(CodecError::BufferTooSmall);
        }
        if self.num_short <= 1 {
            return self.forward(in_frame, out_mdct);
        }

        self.time_buf[..n].copy_from_slice(&self.prev_in);
        self.time_buf[n..2 * n].copy_from_slice(in_frame);
        self.prev_in.copy_from_slice(in_frame);

        let ns = self.n_short;
        let num_short = self.num_short;
        for b in 0..num_short {
            let off = self.half_pad + b * ns;
            self.time_buf_short
                .copy_from_slice(&self.time_buf[off..off + 2 * ns]);
            for (t, &w) in self.time_buf_short.iter_mut().zip(self.short_window.iter()) {
                *t *= w;
            }
            mdct_core_forward(
                MdctKernel {
                    fft: self.fft_short.as_ref(),
                    dct_buf: &mut self.dct_buf_short,
                    fft_buf: &mut self.fft_buf_short,
                    fft_scratch: &mut self.fft_scratch_short,
                    pre_twiddle: &self.pre_twiddle_short,
                    post_twiddle: &self.post_twiddle_short,
                    n: ns,
                    scale: self.scale_short,
                },
                &self.time_buf_short,
                out_mdct,
                num_short,
                b,
            );
        }

        self.scrub_scratch();
        Ok(())
    }

    /// Computes inverse orthonormal Vorbis-windowed long-block IMDCT of `in_mdct` and applies
    /// overlap-add into `out_frame`.
    ///
    /// Performs zero heap allocations and scrubs internal temporary buffers before returning.
    pub fn inverse(&mut self, in_mdct: &[f32], out_frame: &mut [f32]) -> Result<(), CodecError> {
        let n = self.n;
        if in_mdct.len() != n || out_frame.len() != n {
            return Err(CodecError::BufferTooSmall);
        }

        mdct_core_inverse(
            MdctKernel {
                fft: self.fft.as_ref(),
                dct_buf: &mut self.dct_buf,
                fft_buf: &mut self.fft_buf,
                fft_scratch: &mut self.fft_scratch,
                pre_twiddle: &self.pre_twiddle,
                post_twiddle: &self.post_twiddle,
                n,
                scale: self.scale,
            },
            in_mdct,
            1,
            0,
            &self.window,
            &mut self.time_buf,
        );

        for i in 0..n {
            out_frame[i] = self.prev_overlap[i] + self.time_buf[i];
        }
        self.prev_overlap.copy_from_slice(&self.time_buf[n..2 * n]);

        self.scrub_scratch();
        Ok(())
    }

    /// Computes `M` short-block inverse orthonormal IMDCTs from interleaved `in_mdct[k * M + b]`
    /// and applies seamless TDAC overlap-add into `out_frame`.
    pub fn inverse_short(
        &mut self,
        in_mdct: &[f32],
        out_frame: &mut [f32],
    ) -> Result<(), CodecError> {
        let n = self.n;
        if in_mdct.len() != n || out_frame.len() != n {
            return Err(CodecError::BufferTooSmall);
        }
        if self.num_short <= 1 {
            return self.inverse(in_mdct, out_frame);
        }

        self.time_buf[..n].copy_from_slice(&self.prev_overlap);
        self.time_buf[n..2 * n].fill(0.0_f32);

        let ns = self.n_short;
        let num_short = self.num_short;
        for b in 0..num_short {
            mdct_core_inverse(
                MdctKernel {
                    fft: self.fft_short.as_ref(),
                    dct_buf: &mut self.dct_buf_short,
                    fft_buf: &mut self.fft_buf_short,
                    fft_scratch: &mut self.fft_scratch_short,
                    pre_twiddle: &self.pre_twiddle_short,
                    post_twiddle: &self.post_twiddle_short,
                    n: ns,
                    scale: self.scale_short,
                },
                in_mdct,
                num_short,
                b,
                &self.short_window,
                &mut self.time_buf_short,
            );
            let off = self.half_pad + b * ns;
            for i in 0..(2 * ns) {
                self.time_buf[off + i] += self.time_buf_short[i];
            }
        }

        out_frame.copy_from_slice(&self.time_buf[..n]);
        self.prev_overlap.copy_from_slice(&self.time_buf[n..2 * n]);

        self.scrub_scratch();
        Ok(())
    }

    #[inline]
    fn scrub_scratch(&mut self) {
        zeroize_complex_slice(&mut self.fft_buf);
        zeroize_complex_slice(&mut self.fft_scratch);
        zeroize_complex_slice(&mut self.fft_buf_short);
        zeroize_complex_slice(&mut self.fft_scratch_short);
        self.dct_buf.as_mut_slice().zeroize();
        self.dct_buf_short.as_mut_slice().zeroize();
        self.time_buf.as_mut_slice().zeroize();
        self.time_buf_short.as_mut_slice().zeroize();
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
