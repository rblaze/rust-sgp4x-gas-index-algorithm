//! Pure Rust `no_std` / `no_alloc` implementation of Sensirion's VOC and NOx
//! Gas Index Algorithm (v3.2.0) for SGP40 and SGP41 sensors.
//!
//! # Numeric Backends
//!
//! Both [`VocAlgorithm`] and [`NoxAlgorithm`] are generic over a sealed
//! [`Scalar`] backend:
//!
//! - [`Fix16`] ([`FixedVocAlgorithm`], [`FixedNoxAlgorithm`]): Always
//!   available with zero dependencies. Uses pure 32-bit integer Q16.16
//!   fixed-point arithmetic with no floating-point or hardware-divide
//!   instructions, targeting Cortex-M0 and other FPU-less microcontrollers.
//! - `f32` (`FloatVocAlgorithm`, `FloatNoxAlgorithm`): Available when
//!   either the `std` (enabled by default) or `libm` feature is active, using
//!   native hardware floating-point instructions on hosted systems and FPU
//!   microcontrollers.
//!
//! # Cargo Features
//!
//! - `std` *(default)*: Enables hardware `f32` math via `std`.
//! - `libm`: Enables the `f32` backend in `no_std` builds using `libm`.
//! - `serde`: Derives `Serialize` and `Deserialize` on [`VocState`],
//!   [`VocTuning`], [`NoxTuning`], and [`Fix16`].
//! - `defmt`: Derives `defmt::Format` on public configuration, state, and error
//!   types.
//!
//! # Quick Start
//!
//! ```
//! use sgp4x_gas_index_algorithm::FixedVocAlgorithm;
//!
//! let mut voc = FixedVocAlgorithm::new();
//!
//! // First 46 samples at 1 s interval fall within the 45 s sensor blackout.
//! for _ in 0..46 {
//!     assert_eq!(voc.process(30_000), None);
//! }
//!
//! // Subsequent samples yield a VOC index in 1..=500.
//! let index = voc.process(30_000).expect("past blackout");
//! assert!((1..=500).contains(&index));
//! ```

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

#[cfg(feature = "std")]
extern crate std;

mod algorithm;
mod config;
mod engine;
mod fix16;
mod scalar;

pub use algorithm::{NoxAlgorithm, VocAlgorithm, VocState};
pub use config::{
    ConfigError, DEFAULT_SAMPLING_INTERVAL, GAIN_FACTOR_RANGE, GATING_MAX_DURATION_MINUTES_RANGE,
    INDEX_OFFSET_RANGE, LEARNING_TIME_GAIN_HOURS_RANGE, LEARNING_TIME_OFFSET_HOURS_RANGE,
    MAX_SAMPLING_INTERVAL, NoxTuning, STD_INITIAL_RANGE, VocTuning,
};
pub use fix16::Fix16;
pub use scalar::Scalar;

/// Convenience alias for a Q16.16 fixed-point VOC algorithm (Cortex-M0 / no-FPU).
pub type FixedVocAlgorithm = VocAlgorithm<Fix16>;

/// Convenience alias for a Q16.16 fixed-point NOx algorithm (Cortex-M0 / no-FPU).
pub type FixedNoxAlgorithm = NoxAlgorithm<Fix16>;

/// Convenience alias for an `f32` floating-point VOC algorithm (hosted / FPU).
#[cfg(any(feature = "std", feature = "libm"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "libm"))))]
pub type FloatVocAlgorithm = VocAlgorithm<f32>;

/// Convenience alias for an `f32` floating-point NOx algorithm (hosted / FPU).
#[cfg(any(feature = "std", feature = "libm"))]
#[cfg_attr(docsrs, doc(cfg(any(feature = "std", feature = "libm"))))]
pub type FloatNoxAlgorithm = NoxAlgorithm<f32>;
