//! Sealed numeric backend trait abstracting `Fix16` and `f32`.

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub};
use core::time::Duration;

use crate::fix16::Fix16;

/// Internal arithmetic and compile-time constants for each numeric backend.
///
/// Defining all algorithm constants as associated `const` items guarantees they
/// are evaluated at compile time for [`Fix16`], preventing any floating-point
/// instructions from being emitted even in unoptimized debug builds.
pub(crate) mod sealed {
    use super::*;

    pub trait Backend:
        Copy
        + Clone
        + Debug
        + PartialEq
        + PartialOrd
        + Add<Output = Self>
        + AddAssign
        + Sub<Output = Self>
        + Mul<Output = Self>
        + Div<Output = Self>
        + Neg<Output = Self>
    {
        const ZERO: Self;
        const HALF: Self;
        const ONE: Self;
        const FOUR: Self;
        const FIVE: Self;
        const SIXTY: Self;
        const HUNDRED: Self;
        const NEG_HUNDRED: Self;
        const NEG_FIFTY: Self;
        const SIGMOID_MAX_X: Self;
        const C_1440: Self;
        const SECONDS_PER_HOUR: Self;

        const INITIAL_BLACKOUT: Self;
        const SRAW_STD_BONUS_VOC: Self;
        const SRAW_STD_NOX: Self;
        const TAU_INITIAL_MEAN_VOC: Self;
        const TAU_INITIAL_MEAN_NOX: Self;
        const INIT_DURATION_MEAN_VOC: Self;
        const INIT_DURATION_MEAN_NOX: Self;
        const INIT_TRANSITION_MEAN: Self;
        const TAU_INITIAL_VARIANCE: Self;
        const INIT_DURATION_VARIANCE_VOC: Self;
        const INIT_DURATION_VARIANCE_NOX: Self;
        const INIT_TRANSITION_VARIANCE: Self;
        const GATING_THRESHOLD_VOC: Self;
        const GATING_THRESHOLD_NOX: Self;
        const GATING_THRESHOLD_INITIAL: Self;
        const GATING_THRESHOLD_TRANSITION: Self;
        const GATING_MAX_RATIO: Self;
        const ONE_PLUS_GATING_MAX_RATIO: Self;
        const SIGMOID_L: Self;
        const SIGMOID_K_VOC: Self;
        const SIGMOID_X0_VOC: Self;
        const SIGMOID_K_NOX: Self;
        const SIGMOID_X0_NOX: Self;
        const SIGMOID_NOX_SHIFT_SCALE: Self;
        const VOC_INDEX_OFFSET_DEFAULT: Self;
        const NOX_INDEX_OFFSET_DEFAULT: Self;
        const LP_TAU_FAST: Self;
        const LP_TAU_SLOW: Self;
        const LP_TAU_DIFF: Self;
        const LP_ALPHA: Self;
        const PERSISTENCE_UPTIME_GAMMA: Self;
        const GAMMA_SCALING: Self;
        const ADDITIONAL_GAMMA_MEAN_SCALING: Self;
        const GAMMA_MEAN_TOTAL_SCALING: Self;
        const UPTIME_CAP_MAX: Self;

        fn from_i32(x: i32) -> Self;
        fn to_i32_trunc(self) -> i32;
        fn from_duration(duration: Duration) -> Option<Self>;
        fn saturating_add(self, rhs: Self) -> Self;
        fn saturating_sub(self, rhs: Self) -> Self;
        fn saturating_mul(self, rhs: Self) -> Self;
        fn mul_div_positive(self, rhs: Self, denom: Self) -> Self;
        fn mul_div_8(self, rhs: Self) -> Self;
        fn variance_delta_for_scaling(abs_delta: Self, gamma_variance: Self) -> Self;
        fn sqrt(self) -> Self;
        fn exp(self) -> Self;
        fn abs(self) -> Self;
        fn to_le_bytes(self) -> [u8; 4];
        fn from_le_bytes(bytes: [u8; 4]) -> Self;
    }

    impl Backend for Fix16 {
        const ZERO: Self = Fix16::ZERO;
        const HALF: Self = Fix16::from_f64_const(0.5);
        const ONE: Self = Fix16::ONE;
        const FOUR: Self = Fix16::from_f64_const(4.0);
        const FIVE: Self = Fix16::from_f64_const(5.0);
        const SIXTY: Self = Fix16::from_f64_const(60.0);
        const HUNDRED: Self = Fix16::from_f64_const(100.0);
        const NEG_HUNDRED: Self = Fix16::from_f64_const(-100.0);
        const NEG_FIFTY: Self = Fix16::from_f64_const(-50.0);
        // Matches Fix16::exp's upper saturation input so `1 + x.exp()` never overflows.
        const SIGMOID_MAX_X: Self = Fix16::from_f64_const(10.3972);
        const C_1440: Self = Fix16::from_f64_const(1440.0);
        const SECONDS_PER_HOUR: Self = Fix16::from_f64_const(3600.0);

        const INITIAL_BLACKOUT: Self = Fix16::from_f64_const(45.0);
        const SRAW_STD_BONUS_VOC: Self = Fix16::from_f64_const(220.0);
        const SRAW_STD_NOX: Self = Fix16::from_f64_const(2000.0);
        const TAU_INITIAL_MEAN_VOC: Self = Fix16::from_f64_const(20.0);
        const TAU_INITIAL_MEAN_NOX: Self = Fix16::from_f64_const(1200.0);
        const INIT_DURATION_MEAN_VOC: Self = Fix16::from_f64_const(3600.0 * 0.75);
        const INIT_DURATION_MEAN_NOX: Self = Fix16::from_f64_const(3600.0 * 4.75);
        const INIT_TRANSITION_MEAN: Self = Fix16::from_f64_const(0.01);
        const TAU_INITIAL_VARIANCE: Self = Fix16::from_f64_const(2500.0);
        const INIT_DURATION_VARIANCE_VOC: Self = Fix16::from_f64_const(3600.0 * 1.45);
        const INIT_DURATION_VARIANCE_NOX: Self = Fix16::from_f64_const(3600.0 * 5.70);
        const INIT_TRANSITION_VARIANCE: Self = Fix16::from_f64_const(0.01);
        const GATING_THRESHOLD_VOC: Self = Fix16::from_f64_const(340.0);
        const GATING_THRESHOLD_NOX: Self = Fix16::from_f64_const(30.0);
        const GATING_THRESHOLD_INITIAL: Self = Fix16::from_f64_const(510.0);
        const GATING_THRESHOLD_TRANSITION: Self = Fix16::from_f64_const(0.09);
        const GATING_MAX_RATIO: Self = Fix16::from_f64_const(0.3);
        const ONE_PLUS_GATING_MAX_RATIO: Self = Fix16::from_f64_const(1.0 + 0.3);
        const SIGMOID_L: Self = Fix16::from_f64_const(500.0);
        const SIGMOID_K_VOC: Self = Fix16::from_f64_const(-0.0065);
        const SIGMOID_X0_VOC: Self = Fix16::from_f64_const(213.0);
        const SIGMOID_K_NOX: Self = Fix16::from_f64_const(-0.0101);
        const SIGMOID_X0_NOX: Self = Fix16::from_f64_const(614.0);
        const SIGMOID_NOX_SHIFT_SCALE: Self = Fix16::from_f64_const(500.0 / 499.0);
        const VOC_INDEX_OFFSET_DEFAULT: Self = Fix16::from_f64_const(100.0);
        const NOX_INDEX_OFFSET_DEFAULT: Self = Fix16::from_f64_const(1.0);
        const LP_TAU_FAST: Self = Fix16::from_f64_const(20.0);
        const LP_TAU_SLOW: Self = Fix16::from_f64_const(500.0);
        const LP_TAU_DIFF: Self = Fix16::from_f64_const(500.0 - 20.0);
        const LP_ALPHA: Self = Fix16::from_f64_const(-0.2);
        const PERSISTENCE_UPTIME_GAMMA: Self = Fix16::from_f64_const(3.0 * 3600.0);
        const GAMMA_SCALING: Self = Fix16::from_f64_const(64.0);
        const ADDITIONAL_GAMMA_MEAN_SCALING: Self = Fix16::from_f64_const(8.0);
        const GAMMA_MEAN_TOTAL_SCALING: Self = Fix16::from_f64_const(8.0 * 64.0);
        const UPTIME_CAP_MAX: Self = Fix16::from_f64_const(32767.0);

        #[inline(always)]
        fn from_i32(x: i32) -> Self {
            Fix16::from_i32(x)
        }

        #[inline(always)]
        fn to_i32_trunc(self) -> i32 {
            Fix16::to_i32_trunc(self)
        }

        #[inline]
        fn from_duration(duration: Duration) -> Option<Self> {
            Fix16::from_duration(duration)
        }

        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            Fix16::saturating_add(self, rhs)
        }

        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            Fix16::saturating_sub(self, rhs)
        }

        #[inline]
        fn saturating_mul(self, rhs: Self) -> Self {
            Fix16::saturating_mul(self, rhs)
        }

        #[inline]
        fn mul_div_positive(self, rhs: Self, denom: Self) -> Self {
            Fix16::mul_div_positive(self, rhs, denom)
        }

        #[inline]
        fn mul_div_8(self, rhs: Self) -> Self {
            Fix16::mul_div_8(self, rhs)
        }

        #[inline]
        fn variance_delta_for_scaling(abs_delta: Self, gamma_variance: Self) -> Self {
            const ONE_SIXTEENTH: Fix16 = Fix16::from_f64_const(0.0625);
            if gamma_variance <= ONE_SIXTEENTH {
                abs_delta
            } else {
                // At sampling intervals above ~2.5 s, `gamma_variance * delta_sgp^2`
                // can overflow Q16.16 while `std + |delta_sgp| <= 1440`. Weighting
                // `|delta_sgp|` by `sqrt(64 * gamma_variance)` raises
                // `additional_scaling` (which cancels out algebraically) so
                // intermediate variance terms remain within Q16.16.
                Self::GAMMA_SCALING
                    .saturating_mul(gamma_variance)
                    .sqrt()
                    .saturating_mul(abs_delta)
            }
        }

        #[inline]
        fn sqrt(self) -> Self {
            Fix16::sqrt(self)
        }

        #[inline]
        fn exp(self) -> Self {
            Fix16::exp(self)
        }

        #[inline(always)]
        fn abs(self) -> Self {
            Fix16::abs(self)
        }

        #[inline(always)]
        fn to_le_bytes(self) -> [u8; 4] {
            Fix16::to_le_bytes(self)
        }

        #[inline(always)]
        fn from_le_bytes(bytes: [u8; 4]) -> Self {
            Fix16::from_le_bytes(bytes)
        }
    }

    #[cfg(any(feature = "std", feature = "libm"))]
    impl Backend for f32 {
        const ZERO: Self = 0.0;
        const HALF: Self = 0.5;
        const ONE: Self = 1.0;
        const FOUR: Self = 4.0;
        const FIVE: Self = 5.0;
        const SIXTY: Self = 60.0;
        const HUNDRED: Self = 100.0;
        const NEG_HUNDRED: Self = -100.0;
        const NEG_FIFTY: Self = -50.0;
        const SIGMOID_MAX_X: Self = 50.0;
        const C_1440: Self = 1440.0;
        const SECONDS_PER_HOUR: Self = 3600.0;

        const INITIAL_BLACKOUT: Self = 45.0;
        const SRAW_STD_BONUS_VOC: Self = 220.0;
        const SRAW_STD_NOX: Self = 2000.0;
        const TAU_INITIAL_MEAN_VOC: Self = 20.0;
        const TAU_INITIAL_MEAN_NOX: Self = 1200.0;
        const INIT_DURATION_MEAN_VOC: Self = 3600.0 * 0.75;
        const INIT_DURATION_MEAN_NOX: Self = 3600.0 * 4.75;
        const INIT_TRANSITION_MEAN: Self = 0.01;
        const TAU_INITIAL_VARIANCE: Self = 2500.0;
        const INIT_DURATION_VARIANCE_VOC: Self = 3600.0 * 1.45;
        const INIT_DURATION_VARIANCE_NOX: Self = 3600.0 * 5.70;
        const INIT_TRANSITION_VARIANCE: Self = 0.01;
        const GATING_THRESHOLD_VOC: Self = 340.0;
        const GATING_THRESHOLD_NOX: Self = 30.0;
        const GATING_THRESHOLD_INITIAL: Self = 510.0;
        const GATING_THRESHOLD_TRANSITION: Self = 0.09;
        const GATING_MAX_RATIO: Self = 0.3;
        const ONE_PLUS_GATING_MAX_RATIO: Self = 1.0 + 0.3;
        const SIGMOID_L: Self = 500.0;
        const SIGMOID_K_VOC: Self = -0.0065;
        const SIGMOID_X0_VOC: Self = 213.0;
        const SIGMOID_K_NOX: Self = -0.0101;
        const SIGMOID_X0_NOX: Self = 614.0;
        const SIGMOID_NOX_SHIFT_SCALE: Self = 500.0 / 499.0;
        const VOC_INDEX_OFFSET_DEFAULT: Self = 100.0;
        const NOX_INDEX_OFFSET_DEFAULT: Self = 1.0;
        const LP_TAU_FAST: Self = 20.0;
        const LP_TAU_SLOW: Self = 500.0;
        const LP_TAU_DIFF: Self = 500.0 - 20.0;
        const LP_ALPHA: Self = -0.2;
        const PERSISTENCE_UPTIME_GAMMA: Self = 3.0 * 3600.0;
        const GAMMA_SCALING: Self = 64.0;
        const ADDITIONAL_GAMMA_MEAN_SCALING: Self = 8.0;
        const GAMMA_MEAN_TOTAL_SCALING: Self = 8.0 * 64.0;
        const UPTIME_CAP_MAX: Self = 32767.0;

        #[inline(always)]
        fn from_i32(x: i32) -> Self {
            x as f32
        }

        #[inline(always)]
        fn to_i32_trunc(self) -> i32 {
            self as i32
        }

        #[inline]
        fn from_duration(duration: Duration) -> Option<Self> {
            let secs = duration.as_secs_f32();
            if secs > 0.0 && secs.is_finite() {
                Some(secs)
            } else {
                None
            }
        }

        #[inline(always)]
        fn saturating_add(self, rhs: Self) -> Self {
            self + rhs
        }

        #[inline(always)]
        fn saturating_sub(self, rhs: Self) -> Self {
            self - rhs
        }

        #[inline(always)]
        fn saturating_mul(self, rhs: Self) -> Self {
            self * rhs
        }

        #[inline(always)]
        fn mul_div_positive(self, rhs: Self, denom: Self) -> Self {
            (self * rhs) / denom
        }

        #[inline(always)]
        fn mul_div_8(self, rhs: Self) -> Self {
            (self * rhs) / Self::ADDITIONAL_GAMMA_MEAN_SCALING
        }

        #[inline(always)]
        fn variance_delta_for_scaling(abs_delta: Self, _gamma_variance: Self) -> Self {
            abs_delta
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            #[cfg(feature = "std")]
            {
                f32::sqrt(self)
            }
            #[cfg(all(not(feature = "std"), feature = "libm"))]
            {
                libm::sqrtf(self)
            }
        }

        #[inline(always)]
        fn exp(self) -> Self {
            #[cfg(feature = "std")]
            {
                f32::exp(self)
            }
            #[cfg(all(not(feature = "std"), feature = "libm"))]
            {
                libm::expf(self)
            }
        }

        #[inline(always)]
        fn abs(self) -> Self {
            if self < 0.0 { -self } else { self }
        }

        #[inline(always)]
        fn to_le_bytes(self) -> [u8; 4] {
            f32::to_le_bytes(self)
        }

        #[inline(always)]
        fn from_le_bytes(bytes: [u8; 4]) -> Self {
            f32::from_le_bytes(bytes)
        }
    }
}

/// Numeric backend used by [`crate::VocAlgorithm`] and [`crate::NoxAlgorithm`].
///
/// This trait is sealed and implemented for:
/// - [`Fix16`]: Always available, zero-dependency Q16.16 fixed-point arithmetic
///   for FPU-less microcontrollers such as Cortex-M0.
/// - `f32`: Available when either the `std` (default) or `libm` feature is
///   enabled, using native hardware floating-point instructions on hosted and
///   FPU-equipped targets.
pub trait Scalar: sealed::Backend {}

impl Scalar for Fix16 {}

#[cfg(any(feature = "std", feature = "libm"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "libm"))))]
impl Scalar for f32 {}
