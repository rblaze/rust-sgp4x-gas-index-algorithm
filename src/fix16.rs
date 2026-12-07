//! Signed Q16.16 fixed-point arithmetic for FPU-less microcontrollers.
//!
//! Arithmetic semantics match Sensirion's fixed-point C reference
//! implementation (derived from `libfixmath`) so outputs remain bit-exact on
//! Cortex-M0 and other targets without hardware floating-point or divide units.

use core::fmt;
use core::ops::{Add, Neg, Sub};
use core::time::Duration;

/// Signed Q16.16 fixed-point number (16 integer bits, 16 fractional bits).
///
/// Represents values in the range `[-32768.0, 32767.99998474121]` with a
/// resolution of `1 / 65536` (`~1.526e-5`).
///
/// All algorithm operations on `Fix16` use pure 32-bit integer arithmetic with
/// no floating-point instructions, making it suitable for Cortex-M0 and other
/// FPU-less targets.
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
    /// Minimum representable value / overflow sentinel (`0x8000_0000`).
    pub const MIN: Self = Self(i32::MIN);
    /// Overflow sentinel matching `libfixmath`'s `FIX16_OVERFLOW`.
    const OVERFLOW: Self = Self(i32::MIN);

    /// Creates a `Fix16` from its raw Q16.16 `i32` representation.
    #[inline]
    pub const fn from_raw(raw: i32) -> Self {
        Self(raw)
    }

    /// Returns the raw Q16.16 `i32` representation.
    #[inline]
    pub const fn to_raw(self) -> i32 {
        self.0
    }

    /// Creates a `Fix16` from a 16-bit signed integer.
    #[inline]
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
    pub const fn to_i32_trunc(self) -> i32 {
        if self.0 >= 0 {
            self.0 >> 16
        } else {
            -(self.0.wrapping_neg() >> 16)
        }
    }

    /// Encodes the raw Q16.16 value as little-endian bytes for persistent storage.
    #[inline]
    pub const fn to_le_bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }

    /// Decodes a `Fix16` from little-endian bytes.
    #[inline]
    pub const fn from_le_bytes(bytes: [u8; 4]) -> Self {
        Self(i32::from_le_bytes(bytes))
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

    /// Multiplies two `Fix16` values with rounding and overflow detection.
    ///
    /// Uses a 16-bit split product (`u32` only) to avoid 64-bit multiplication
    /// helpers on 32-bit MCUs like Cortex-M0.
    pub(crate) fn mul(self, rhs: Self) -> Self {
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
        let (mut product_lo, carry) = bd.overflowing_add(ad_cb_temp);
        if carry {
            product_hi = product_hi.wrapping_add(1);
        }

        // Upper 17 bits must be zero to fit in signed Q16.16.
        if (product_hi >> 15) != 0 {
            return Self::OVERFLOW;
        }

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
    pub(crate) fn div(self, rhs: Self) -> Self {
        if rhs.0 == 0 {
            return Self::MIN;
        }

        let mut remainder = self.0.unsigned_abs();
        let mut divider = rhs.0.unsigned_abs();

        let mut quotient: u32 = 0;
        let mut bit: u32 = 0x0001_0000;

        // Shift divider left until divider >= remainder.
        while divider < remainder {
            divider <<= 1;
            bit <<= 1;
        }

        if bit == 0 {
            return Self::OVERFLOW;
        }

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
            if result == Self::MIN.0 {
                return Self::OVERFLOW;
            }
            result = result.wrapping_neg();
        }
        Self(result)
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
                res = res.mul(factor);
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
        Self(self.0.wrapping_add(rhs.0))
    }
}

impl Sub for Fix16 {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self(self.0.wrapping_sub(rhs.0))
    }
}

impl Neg for Fix16 {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self::Output {
        Self(self.0.wrapping_neg())
    }
}

impl fmt::Display for Fix16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let neg = self.0 < 0;
        let abs = self.0.unsigned_abs();
        let int_part = abs >> 16;
        // Scale 16-bit fraction to 4 decimal places without using floats.
        let frac_part = (((abs & 0xFFFF) as u64 * 10_000) + 32_768) >> 16;
        if neg {
            write!(f, "-{int_part}.{frac_part:04}")
        } else {
            write!(f, "{int_part}.{frac_part:04}")
        }
    }
}
