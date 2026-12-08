//! Signed Q16.16 fixed-point arithmetic for FPU-less microcontrollers.
//!
//! Uses pure 32-bit integer algorithms (derived from Sensirion's fixed-point C
//! reference / `libfixmath`) so Cortex-M0 and other targets without hardware
//! floating-point or divide units require no soft-float or 64-bit helpers.

use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use core::time::Duration;

/// Signed Q16.16 fixed-point number (16 integer bits, 16 fractional bits).
///
/// Represents values in the range `[-32768.0, 32767.99998474121]` with a
/// resolution of `1 / 65536` (`~1.526e-5`).
///
/// All algorithm operations on `Fix16` use pure 32-bit integer arithmetic with
/// no floating-point instructions, making it suitable for Cortex-M0 and other
/// FPU-less targets.
///
/// Implements standard arithmetic operators (`+`, `-`, `*`, `/`, unary `-`).
/// Division by zero panics; overflow panics when debug assertions are enabled
/// and wraps in release builds, matching Rust's integer semantics.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[repr(transparent)]
pub struct Fix16(i32);

impl Fix16 {
    /// Raw representation of `0.0`.
    pub const ZERO: Self = Self(0);
    /// Raw representation of `1.0` (`0x0001_0000`).
    pub const ONE: Self = Self(0x0001_0000);
    /// Maximum representable value (`32767.99998474121`, `0x7FFF_FFFF`).
    pub const MAX: Self = Self(i32::MAX);
    /// Minimum representable value (`-32768.0`, `0x8000_0000`).
    pub const MIN: Self = Self(i32::MIN);

    /// Creates a `Fix16` from its raw Q16.16 `i32` representation.
    #[inline]
    #[must_use]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw Q16.16 `i32` representation.
    #[inline]
    #[must_use]
    pub const fn to_raw(self) -> i32 {
        self.0
    }

    /// Creates a `Fix16` from a 16-bit signed integer.
    #[inline]
    #[must_use]
    pub const fn from_i16(value: i16) -> Self {
        Self((value as i32) << 16)
    }

    /// Creates a `Fix16` from an `i32` integer value (matching `fix16_from_int`).
    #[inline]
    pub(crate) const fn from_i32(value: i32) -> Self {
        Self(value.wrapping_shl(16))
    }

    /// Truncates toward zero to an `i32` integer (matching `fix16_cast_to_int`).
    #[inline]
    #[must_use]
    pub const fn to_i32_trunc(self) -> i32 {
        if self.0 >= 0 {
            self.0 >> 16
        } else {
            -((self.0.unsigned_abs() >> 16) as i32)
        }
    }

    /// Encodes the raw Q16.16 value as little-endian bytes for persistent storage.
    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }

    /// Decodes a `Fix16` from little-endian bytes.
    #[inline]
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self(i32::from_le_bytes(bytes))
    }

    /// Saturating fixed-point addition, clamping at [`Self::MIN`] and [`Self::MAX`].
    #[inline]
    #[must_use]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self(self.0.saturating_add(rhs.0))
    }

    /// Saturating fixed-point subtraction, clamping at [`Self::MIN`] and [`Self::MAX`].
    #[inline]
    #[must_use]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }

    /// Saturating fixed-point multiplication with half-up rounding, clamping at
    /// [`Self::MIN`] and [`Self::MAX`] instead of overflowing.
    #[must_use]
    pub fn saturating_mul(self, rhs: Self) -> Self {
        if self.0 == 0 || rhs.0 == 0 {
            return Self::ZERO;
        }
        let neg = (self.0 < 0) != (rhs.0 < 0);
        let (mut product_hi, product_lo) = Self::unsigned_wide_mul(self, rhs);

        let (rounded_lo, round_carry) = product_lo.overflowing_add(0x8000);
        if round_carry {
            product_hi = product_hi.wrapping_add(1);
        }

        if (product_hi >> 15) != 0 {
            return if neg { Self::MIN } else { Self::MAX };
        }

        let mag = ((product_hi << 16) | (rounded_lo >> 16)) as i32;
        Self(if neg { -mag } else { mag })
    }

    /// Compile-time conversion from `f64` matching Sensirion's `F16(x)` macro.
    ///
    /// Only invoked in `const` contexts so no runtime floating-point code is
    /// emitted on targets without an FPU.
    #[inline]
    pub(crate) const fn from_f64_const(x: f64) -> Self {
        let scaled = x * 65536.0;
        let rounded = if x >= 0.0 { scaled + 0.5 } else { scaled - 0.5 };
        Self(rounded as i32)
    }

    /// Converts a positive `Duration` in seconds to `Fix16` without floats.
    ///
    /// Returns `None` if `duration` exceeds the `Fix16` range or rounds to zero.
    pub(crate) fn from_duration(duration: Duration) -> Option<Self> {
        let secs = duration.as_secs();
        if secs > i16::MAX as u64 {
            return None;
        }
        let int_part = (secs as i32) << 16;
        let subsec_nanos = duration.subsec_nanos();
        let frac_part = if subsec_nanos == 0 {
            0
        } else {
            // Round sub-second nanoseconds to nearest 1/65536 s tick.
            (((subsec_nanos as u64) * 65_536 + 500_000_000) / 1_000_000_000) as i32
        };
        let raw = int_part.checked_add(frac_part)?;
        if raw <= 0 { None } else { Some(Self(raw)) }
    }

    /// Computes the unsigned 64-bit Q32.32 magnitude product `|self| * |rhs|`
    /// as `(hi, lo)` using pure 32-bit arithmetic.
    #[inline]
    fn unsigned_wide_mul(self, rhs: Self) -> (u32, u32) {
        let abs0 = self.0.unsigned_abs();
        let abs1 = rhs.0.unsigned_abs();

        let a = abs0 >> 16;
        let b = abs0 & 0xFFFF;
        let c = abs1 >> 16;
        let d = abs1 & 0xFFFF;

        let ac = a.wrapping_mul(c);
        let ad_cb = a.wrapping_mul(d).wrapping_add(c.wrapping_mul(b));
        let bd = b.wrapping_mul(d);

        let mut product_hi = ac.wrapping_add(ad_cb >> 16);
        let ad_cb_temp = ad_cb << 16;
        let (product_lo, carry) = bd.overflowing_add(ad_cb_temp);
        if carry {
            product_hi = product_hi.wrapping_add(1);
        }
        (product_hi, product_lo)
    }

    /// Multiplies two `Fix16` values with rounding using a 16-bit split product
    /// (`u32` only) to avoid 64-bit multiplication helpers on 32-bit MCUs like
    /// Cortex-M0.
    fn mul_impl(self, rhs: Self) -> Self {
        let (mut product_hi, mut product_lo) = Self::unsigned_wide_mul(self, rhs);

        // Upper 17 bits must be zero to fit in signed Q16.16.
        debug_assert!(
            (product_hi >> 15) == 0,
            "attempt to multiply Fix16 with overflow"
        );

        // Round half up before discarding the lowest 16 bits.
        let (rounded_lo, round_carry) = product_lo.overflowing_add(0x8000);
        product_lo = rounded_lo;
        if round_carry {
            product_hi = product_hi.wrapping_add(1);
        }

        let mut result = ((product_hi << 16) | (product_lo >> 16)) as i32;
        if (self.0 < 0) != (rhs.0 < 0) {
            result = result.wrapping_neg();
        }
        Self(result)
    }

    /// Divides `self` by `rhs` using binary restoring division (`u32` only).
    ///
    /// Avoids hardware divide instructions and 64-bit division helpers, which
    /// are absent on Cortex-M0.
    fn div_impl(self, rhs: Self) -> Self {
        assert!(rhs.0 != 0, "attempt to divide Fix16 by zero");

        let mut remainder = self.0.unsigned_abs();
        let mut divider = rhs.0.unsigned_abs();

        let mut quotient: u32 = 0;
        let mut bit: u32 = 0x0001_0000;

        // Shift divider left until divider >= remainder.
        while divider < remainder {
            divider <<= 1;
            bit <<= 1;
        }

        debug_assert!(bit != 0, "attempt to divide Fix16 with overflow");

        if (divider & 0x8000_0000) != 0 {
            if remainder >= divider {
                quotient |= bit;
                remainder -= divider;
            }
            divider >>= 1;
            bit >>= 1;
        }

        while bit != 0 && remainder != 0 {
            if remainder >= divider {
                quotient |= bit;
                remainder -= divider;
            }
            remainder <<= 1;
            bit >>= 1;
        }

        if remainder >= divider {
            quotient = quotient.wrapping_add(1);
        }

        let mut result = quotient as i32;
        if (self.0 < 0) != (rhs.0 < 0) {
            debug_assert!(
                result != Self::MIN.0,
                "attempt to divide Fix16 with overflow"
            );
            result = result.wrapping_neg();
        }
        Self(result)
    }

    /// Computes `(self * rhs) / 8` with saturation, preserving exact two-step
    /// `(self * rhs) / 8` rounding when `self * rhs` fits in `Fix16` while
    /// avoiding intermediate Q16.16 overflow for larger products.
    pub(crate) fn mul_div_8(self, rhs: Self) -> Self {
        if self.0 == 0 || rhs.0 == 0 {
            return Self::ZERO;
        }
        let neg = (self.0 < 0) != (rhs.0 < 0);
        let (product_hi, product_lo) = Self::unsigned_wide_mul(self, rhs);

        let (rounded_lo, round_carry) = product_lo.overflowing_add(0x8000);
        let rounded_hi = product_hi.wrapping_add(u32::from(round_carry));
        if (rounded_hi >> 15) == 0 {
            // Fits in signed Q16.16: preserve bit-exact two-step rounding with C reference.
            let mag = ((rounded_hi << 16) | (rounded_lo >> 16)) as i32;
            let prod = Self(if neg { -mag } else { mag });
            return prod / Self::from_i32(8);
        }

        // Shift Q32.32 product right by 19 bits (16 fractional + log2(8)) with half-up rounding.
        let (lo2, carry2) = product_lo.overflowing_add(1 << 18);
        let hi2 = product_hi.wrapping_add(u32::from(carry2));
        if (hi2 >> 18) != 0 {
            return if neg { Self::MIN } else { Self::MAX };
        }
        let mag = ((hi2 << 13) | (lo2 >> 19)) as i32;
        Self(if neg { -mag } else { mag })
    }

    /// Computes `(self * rhs) / denom` for non-negative initialization constants
    /// without overflowing intermediate Q16.16 products.
    pub(crate) fn mul_div_positive(self, rhs: Self, denom: Self) -> Self {
        debug_assert!(self.0 >= 0 && rhs.0 >= 0 && denom.0 > 0);
        let num = (self.0 as u64) * (rhs.0 as u64);
        let d = denom.0 as u64;
        let rounded = (num + (d / 2)) / d;
        Self(rounded.min(i32::MAX as u64) as i32)
    }

    /// Returns the square root of a non-negative `Fix16` (`u32` only).
    pub(crate) fn sqrt(self) -> Self {
        if self.0 <= 0 {
            return Self::ZERO;
        }

        let mut num = self.0 as u32;
        let mut result: u32 = 0;
        let mut bit: u32 = 1u32 << 30;

        while bit > num {
            bit >>= 2;
        }

        // Two passes compute the 24 most-significant bits, then the remaining 8
        // fractional bits without requiring 64-bit integers.
        for n in 0..2 {
            while bit != 0 {
                if num >= result + bit {
                    num -= result + bit;
                    result = (result >> 1) + bit;
                } else {
                    result >>= 1;
                }
                bit >>= 2;
            }

            if n == 0 {
                if num > 65_535 {
                    num -= result;
                    num = (num << 16).wrapping_sub(0x8000);
                    result = (result << 16).wrapping_add(0x8000);
                } else {
                    num <<= 16;
                    result <<= 16;
                }
                bit = 1u32 << 14;
            }
        }

        if num > result {
            result = result.wrapping_add(1);
        }

        Self(result as i32)
    }

    /// Approximates `e^self` using Sensirion's 4-entry radix-8 lookup table.
    ///
    /// Optimized for minimal code size on embedded targets and matches the C
    /// fixed-point reference bit-for-bit.
    pub(crate) fn exp(self) -> Self {
        // Precomputed exp(+/- x) for x in {1, 1/8, 1/64, 1/512}.
        const EXP_POS: [Fix16; 4] = [
            Fix16::from_f64_const(core::f64::consts::E),
            Fix16::from_f64_const(1.1331485),
            Fix16::from_f64_const(1.0157477),
            Fix16::from_f64_const(1.0019550),
        ];
        const EXP_NEG: [Fix16; 4] = [
            Fix16::from_f64_const(0.3678794),
            Fix16::from_f64_const(0.8824969),
            Fix16::from_f64_const(0.9844964),
            Fix16::from_f64_const(0.9980488),
        ];
        const EXP_MAX_INPUT: Fix16 = Fix16::from_f64_const(10.3972);
        const EXP_MIN_INPUT: Fix16 = Fix16::from_f64_const(-11.7835);

        if self.0 >= EXP_MAX_INPUT.0 {
            return Self::MAX;
        }
        if self.0 <= EXP_MIN_INPUT.0 {
            return Self::ZERO;
        }

        let (mut x, table) = if self.0 < 0 {
            (self.0.wrapping_neg(), &EXP_NEG)
        } else {
            (self.0, &EXP_POS)
        };

        let mut res = Self::ONE;
        let mut arg = Self::ONE.0;
        for &factor in table {
            while x >= arg {
                res *= factor;
                x -= arg;
            }
            arg >>= 3;
        }
        res
    }

    /// Returns the absolute value.
    #[inline]
    pub(crate) fn abs(self) -> Self {
        if self.0 < 0 {
            Self(self.0.wrapping_neg())
        } else {
            self
        }
    }
}

impl Add for Fix16 {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self(self.0 + rhs.0)
    }
}

impl AddAssign for Fix16 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl Sub for Fix16 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0 - rhs.0)
    }
}

impl SubAssign for Fix16 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Mul for Fix16 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        self.mul_impl(rhs)
    }
}

impl MulAssign for Fix16 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl Div for Fix16 {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        self.div_impl(rhs)
    }
}

impl DivAssign for Fix16 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl Neg for Fix16 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(-self.0)
    }
}

impl From<i16> for Fix16 {
    #[inline]
    fn from(value: i16) -> Self {
        Self::from_i16(value)
    }
}

impl fmt::Display for Fix16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let neg = self.0 < 0;
        let abs = self.0.unsigned_abs();
        let mut int_part = abs >> 16;
        // Scale 16-bit fraction to 4 decimal places without using floats.
        let mut frac_part = (((abs & 0xFFFF) as u64 * 10_000) + 32_768) >> 16;
        if frac_part >= 10_000 {
            int_part += 1;
            frac_part = 0;
        }
        if neg {
            write!(f, "-{int_part}.{frac_part:04}")
        } else {
            write!(f, "{int_part}.{frac_part:04}")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basics_conversions_and_formatting() {
        let a = Fix16::from_i16(42);
        assert_eq!(a, Fix16::from(42i16));
        assert_eq!(a.to_i32_trunc(), 42);
        assert_eq!(Fix16::from_le_bytes(a.to_le_bytes()), a);
        assert_eq!(Fix16::from_raw(a.to_raw()), a);
        assert_eq!(Fix16::default(), Fix16::ZERO);

        let pos_frac = Fix16::from_raw((3 << 16) + 0xFFFF);
        assert_eq!(pos_frac.to_i32_trunc(), 3);

        let neg = Fix16::from_raw(-((3 << 16) + 0x8000));
        assert_eq!(neg.to_i32_trunc(), -3);

        assert_eq!(Fix16::ZERO.to_i32_trunc(), 0);
        assert_eq!(Fix16::MAX.to_i32_trunc(), 32_767);
        assert_eq!(Fix16::MIN.to_i32_trunc(), -32_768);

        assert_eq!(
            Fix16::from_i16(10) + Fix16::from_i16(5),
            Fix16::from_i16(15)
        );
        assert_eq!(
            Fix16::from_i16(10) - Fix16::from_i16(15),
            Fix16::from_i16(-5)
        );
        assert_eq!(-Fix16::from_i16(7), Fix16::from_i16(-7));
        assert!(Fix16::MIN < Fix16::ZERO && Fix16::ZERO < Fix16::ONE && Fix16::ONE < Fix16::MAX);

        #[cfg(feature = "std")]
        {
            assert_eq!(std::format!("{}", Fix16::ZERO), "0.0000");
            assert_eq!(std::format!("{a}"), "42.0000");
            assert_eq!(std::format!("{neg}"), "-3.5000");
            // Fractional part near 1.0 carries cleanly into the integer part.
            assert_eq!(std::format!("{}", Fix16::from_raw(0xFFFF)), "1.0000");
            assert_eq!(std::format!("{}", Fix16::from_raw(-0xFFFF)), "-1.0000");
            assert_eq!(std::format!("{}", Fix16::MAX), "32768.0000");
            assert_eq!(std::format!("{}", Fix16::MIN), "-32768.0000");
        }
    }

    #[test]
    fn from_f64_const_rounds_nearest() {
        assert_eq!(Fix16::from_f64_const(0.0), Fix16::ZERO);
        assert_eq!(Fix16::from_f64_const(1.0), Fix16::ONE);
        assert_eq!(Fix16::from_f64_const(-1.0), Fix16::from_raw(-0x0001_0000));
        assert_eq!(Fix16::from_f64_const(0.5), Fix16::from_raw(0x0000_8000));
        assert_eq!(Fix16::from_f64_const(-0.5), Fix16::from_raw(-0x0000_8000));
        assert_eq!(Fix16::from_f64_const(2.25), Fix16::from_raw(0x0002_4000));
    }

    #[test]
    fn from_duration_edge_cases() {
        assert_eq!(Fix16::from_duration(Duration::ZERO), None);
        assert_eq!(Fix16::from_duration(Duration::from_nanos(1)), None);
        assert_eq!(
            Fix16::from_duration(Duration::from_secs(1)),
            Some(Fix16::ONE)
        );
        assert_eq!(
            Fix16::from_duration(Duration::from_millis(500)),
            Some(Fix16::from_raw(0x0000_8000))
        );
        assert_eq!(
            Fix16::from_duration(Duration::from_secs(i16::MAX as u64)),
            Some(Fix16::from_i16(i16::MAX))
        );
        assert_eq!(
            Fix16::from_duration(Duration::from_secs(i16::MAX as u64 + 1)),
            None
        );
        assert_eq!(
            Fix16::from_duration(Duration::new(i16::MAX as u64, 999_999_999)),
            None
        );
    }

    #[test]
    fn mul_basic_and_signs() {
        let two = Fix16::from_i16(2);
        let three_half = Fix16::from_f64_const(3.5);
        let neg_two = Fix16::from_i16(-2);

        assert_eq!(two * three_half, Fix16::from_i16(7));
        assert_eq!(neg_two * three_half, Fix16::from_i16(-7));
        assert_eq!(neg_two * neg_two, Fix16::from_i16(4));
        assert_eq!(Fix16::ZERO * three_half, Fix16::ZERO);
        assert_eq!(Fix16::ONE * three_half, three_half);

        // 0.5 * 0.5 = 0.25
        let half = Fix16::from_f64_const(0.5);
        assert_eq!(half * half, Fix16::from_f64_const(0.25));
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "overflow")]
    fn mul_overflow_panics_in_debug() {
        let big = Fix16::from_i16(200);
        let _ = big * big;
    }

    #[test]
    fn div_basic_and_signs() {
        let seven = Fix16::from_i16(7);
        let two = Fix16::from_i16(2);
        let neg_two = Fix16::from_i16(-2);

        assert_eq!(seven / two, Fix16::from_f64_const(3.5));
        assert_eq!(seven / neg_two, Fix16::from_f64_const(-3.5));
        assert_eq!((-seven) / neg_two, Fix16::from_f64_const(3.5));
        assert_eq!(Fix16::ZERO / two, Fix16::ZERO);
    }

    #[test]
    #[should_panic(expected = "divide Fix16 by zero")]
    fn div_by_zero_panics() {
        let _ = Fix16::from_i16(7) / Fix16::ZERO;
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "overflow")]
    fn div_overflow_panics_in_debug() {
        let tiny = Fix16::from_raw(1);
        let _ = Fix16::from_i16(1000) / tiny;
    }

    #[test]
    fn mul_div_positive_avoids_intermediate_overflow() {
        // 512 * 3600 would overflow Fix16::mul, but (512 * 3600) / 3600 == 512.
        let a = Fix16::from_i16(512);
        let b = Fix16::from_i16(3600);
        assert_eq!(a.mul_div_positive(b, b), a);

        // Result exceeding Fix16::MAX saturates to Fix16::MAX.
        let big = Fix16::from_i16(30_000);
        assert_eq!(big.mul_div_positive(big, Fix16::ONE), Fix16::MAX);
    }

    #[test]
    fn sqrt_accuracy_and_non_positive() {
        assert_eq!(Fix16::ZERO.sqrt(), Fix16::ZERO);
        assert_eq!(Fix16::from_i16(-4).sqrt(), Fix16::ZERO);
        assert_eq!(Fix16::ONE.sqrt(), Fix16::ONE);
        assert_eq!(Fix16::from_i16(4).sqrt(), Fix16::from_i16(2));
        assert_eq!(Fix16::from_i16(9).sqrt(), Fix16::from_i16(3));
        assert_eq!(Fix16::from_i16(10_000).sqrt(), Fix16::from_i16(100));
        assert_eq!(
            Fix16::from_f64_const(0.25).sqrt(),
            Fix16::from_f64_const(0.5)
        );

        // sqrt(2) ~= 1.41421356 -> 92682 in Q16.16 (within 1 LSB)
        let sqrt2 = Fix16::from_i16(2).sqrt();
        assert!(
            (sqrt2.to_raw() - Fix16::from_f64_const(core::f64::consts::SQRT_2).to_raw()).abs() <= 1
        );
    }

    #[test]
    fn exp_bounds_and_values() {
        assert_eq!(Fix16::ZERO.exp(), Fix16::ONE);
        assert_eq!(Fix16::from_i16(11).exp(), Fix16::MAX);
        assert_eq!(Fix16::from_i16(-12).exp(), Fix16::ZERO);

        // exp(1) ~= e (2.71828...)
        let e_pos = Fix16::ONE.exp();
        assert!((e_pos.to_raw() - Fix16::from_f64_const(core::f64::consts::E).to_raw()).abs() <= 2);

        // exp(-1) ~= 0.36788
        let e_neg = Fix16::from_i16(-1).exp();
        assert!((e_neg.to_raw() - Fix16::from_f64_const(0.3678794).to_raw()).abs() <= 2);
    }

    #[test]
    fn abs_values() {
        assert_eq!(Fix16::ZERO.abs(), Fix16::ZERO);
        assert_eq!(Fix16::from_i16(5).abs(), Fix16::from_i16(5));
        assert_eq!(Fix16::from_i16(-5).abs(), Fix16::from_i16(5));
        assert_eq!(Fix16::MIN.abs(), Fix16::MIN);
    }

    #[test]
    fn saturating_ops_and_mul_div_8() {
        assert_eq!(Fix16::MAX.saturating_add(Fix16::ONE), Fix16::MAX);
        assert_eq!(Fix16::MIN.saturating_sub(Fix16::ONE), Fix16::MIN);
        assert_eq!(
            Fix16::from_i16(10).saturating_add(Fix16::from_i16(-3)),
            Fix16::from_i16(7)
        );
        assert_eq!(
            Fix16::from_i16(10).saturating_sub(Fix16::from_i16(15)),
            Fix16::from_i16(-5)
        );

        let big = Fix16::from_i16(1000);
        let neg_big = Fix16::from_i16(-1000);
        assert_eq!(big.saturating_mul(big), Fix16::MAX);
        assert_eq!(big.saturating_mul(neg_big), Fix16::MIN);
        assert_eq!(neg_big.saturating_mul(neg_big), Fix16::MAX);
        assert_eq!(Fix16::MIN.saturating_mul(Fix16::ZERO), Fix16::ZERO);
        assert_eq!(Fix16::ZERO.saturating_mul(Fix16::MIN), Fix16::ZERO);
        assert_eq!(Fix16::MIN.saturating_mul(Fix16::ONE), Fix16::MIN);
        assert_eq!(
            Fix16::from_i16(-2).saturating_mul(Fix16::from_f64_const(3.5)),
            Fix16::from_i16(-7)
        );

        // Intermediate product 256 * 256 = 65536 overflows Fix16, but / 8 == 8192 fits.
        let c256 = Fix16::from_i16(256);
        assert_eq!(c256.mul_div_8(c256), Fix16::from_i16(8192));
        assert_eq!(c256.mul_div_8(-c256), Fix16::from_i16(-8192));
        // When product > 8 * 32767, mul_div_8 saturates cleanly.
        assert_eq!(big.mul_div_8(big), Fix16::MAX);
        assert_eq!(big.mul_div_8(neg_big), Fix16::MIN);
        // When product fits in Fix16, mul_div_8 matches `(a * b) / 8`.
        let g = Fix16::from_f64_const(24.38);
        let d = Fix16::from_f64_const(-123.45);
        assert_eq!(g.mul_div_8(d), (g * d) / Fix16::from_i16(8));
    }
}
