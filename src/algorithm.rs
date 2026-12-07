//! Public [`VocAlgorithm`], [`NoxAlgorithm`], and [`VocState`] types.

use core::time::Duration;

use crate::config::{ConfigError, DEFAULT_SAMPLING_INTERVAL, NoxTuning, VocTuning};
use crate::engine::{AlgorithmKind, GasIndexEngine};
use crate::scalar::Scalar;

/// Snapshot of [`VocAlgorithm`] internal estimator state for persistence across
/// short power interruptions.
///
/// Per Sensirion's specification:
/// - Save state only after at least 3 hours of continuous VOC operation.
/// - Restore state only after interruptions shorter than 10 minutes.
/// - State persistence applies exclusively to VOC, not NOx.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct VocState<B: Scalar> {
    state0: B,
    state1: B,
}

impl<B: Scalar> VocState<B> {
    /// Creates a `VocState` from raw backend scalar values (`state0`, `state1`).
    #[inline]
    #[must_use]
    pub const fn from_raw(state0: B, state1: B) -> Self {
        Self { state0, state1 }
    }

    /// Returns the raw backend scalar values `(state0, state1)`.
    #[inline]
    #[must_use]
    pub const fn to_raw(self) -> (B, B) {
        (self.state0, self.state1)
    }

    /// Encodes the state as 8 little-endian bytes suitable for flash or EEPROM
    /// storage.
    ///
    /// The encoding is specific to the numeric backend `B` (`Fix16` vs `f32`)
    /// and is not interchangeable across backends.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 8] {
        let a = self.state0.to_le_bytes();
        let b = self.state1.to_le_bytes();
        [a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]]
    }

    /// Decodes a `VocState` previously encoded with [`Self::to_le_bytes`] using
    /// the same numeric backend `B`.
    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 8]) -> Self {
        let state0 = B::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let state1 = B::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        Self { state0, state1 }
    }
}

/// Sensirion VOC Index Algorithm for SGP40 and SGP41 raw VOC signals (`SRAW_VOC`).
///
/// Generic over the numeric backend `B: Scalar`:
/// - Use [`crate::Fix16`] (or [`crate::FixedVocAlgorithm`]) on FPU-less MCUs
///   such as Cortex-M0.
/// - Use `f32` (or `FloatVocAlgorithm`) on hosted systems and FPU MCUs when
///   the `std` or `libm` feature is enabled.
///
/// Call [`Self::process`] at the configured sampling interval (default `1 s`).
#[derive(Clone, Debug)]
pub struct VocAlgorithm<B: Scalar> {
    engine: GasIndexEngine<B>,
}

impl<B: Scalar> Default for VocAlgorithm<B> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Scalar> VocAlgorithm<B> {
    /// Creates a new VOC algorithm instance with default tuning parameters and
    /// a `1 s` sampling interval.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        // Default tuning and 1 s interval are always valid for every Scalar.
        Self::try_with_config(DEFAULT_SAMPLING_INTERVAL, VocTuning::default())
            .expect("default VOC configuration is valid")
    }

    /// Creates a new VOC algorithm instance with a custom sampling interval and
    /// tuning parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `sampling_interval` is zero or exceeds
    /// [`crate::MAX_SAMPLING_INTERVAL`], or if any field in `tuning` falls
    /// outside Sensirion's documented bounds.
    pub fn try_with_config(
        sampling_interval: Duration,
        tuning: VocTuning,
    ) -> Result<Self, ConfigError> {
        tuning.validate()?;
        let engine = GasIndexEngine::try_new(AlgorithmKind::Voc, sampling_interval, tuning.into())?;
        Ok(Self { engine })
    }

    /// Resets all internal estimator and filter states while preserving the
    /// configured sampling interval and tuning parameters.
    ///
    /// Call this when resuming operation after a measurement interruption.
    #[inline]
    pub fn reset(&mut self) {
        self.engine.reset();
    }

    /// Processes a single raw `SRAW_VOC` tick reading from an SGP40/SGP41 sensor.
    ///
    /// Returns `None` during the initial 45-second sensor blackout period, and
    /// `Some(index)` in the range `1..=500` afterwards.
    #[inline]
    pub fn process(&mut self, sraw: u16) -> Option<u16> {
        self.engine.process(sraw)
    }

    /// Returns the current internal estimator state for persistence across
    /// short power interruptions.
    ///
    /// Sensirion recommends saving state only after at least 3 hours of
    /// continuous operation.
    #[inline]
    #[must_use]
    pub fn state(&self) -> VocState<B> {
        let (state0, state1) = self.engine.states();
        VocState::from_raw(state0, state1)
    }

    /// Restores a previously saved estimator state to skip the initial learning
    /// phase after a short interruption (under 10 minutes).
    ///
    /// Call once immediately after construction or [`Self::reset`]. `state`
    /// must come from a prior [`Self::state`] call on the same backend (and
    /// contain finite values when using `f32`).
    #[inline]
    pub fn set_state(&mut self, state: VocState<B>) {
        let (state0, state1) = state.to_raw();
        self.engine.set_states(state0, state1);
    }

    /// Returns the configured sampling interval.
    #[inline]
    #[must_use]
    pub fn sampling_interval(&self) -> Duration {
        self.engine.sampling_interval()
    }

    /// Returns the active VOC tuning parameters.
    #[inline]
    #[must_use]
    pub fn tuning(&self) -> VocTuning {
        let t = self.engine.raw_tuning();
        VocTuning {
            index_offset: t.index_offset,
            learning_time_offset_hours: t.learning_time_offset_hours,
            learning_time_gain_hours: t.learning_time_gain_hours,
            gating_max_duration_minutes: t.gating_max_duration_minutes,
            std_initial: t.std_initial,
            gain_factor: t.gain_factor,
        }
    }
}

/// Sensirion NOx Index Algorithm for SGP41 raw NOx signals (`SRAW_NOX`).
///
/// Generic over the numeric backend `B: Scalar`:
/// - Use [`crate::Fix16`] (or [`crate::FixedNoxAlgorithm`]) on FPU-less MCUs
///   such as Cortex-M0.
/// - Use `f32` (or `FloatNoxAlgorithm`) on hosted systems and FPU MCUs when
///   the `std` or `libm` feature is enabled.
///
/// Call [`Self::process`] at the configured sampling interval (default `1 s`).
#[derive(Clone, Debug)]
pub struct NoxAlgorithm<B: Scalar> {
    engine: GasIndexEngine<B>,
}

impl<B: Scalar> Default for NoxAlgorithm<B> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Scalar> NoxAlgorithm<B> {
    /// Creates a new NOx algorithm instance with default tuning parameters and
    /// a `1 s` sampling interval.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        // Default tuning and 1 s interval are always valid for every Scalar.
        Self::try_with_config(DEFAULT_SAMPLING_INTERVAL, NoxTuning::default())
            .expect("default NOx configuration is valid")
    }

    /// Creates a new NOx algorithm instance with a custom sampling interval and
    /// tuning parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if `sampling_interval` is zero or exceeds
    /// [`crate::MAX_SAMPLING_INTERVAL`], or if any field in `tuning` falls
    /// outside Sensirion's documented bounds.
    pub fn try_with_config(
        sampling_interval: Duration,
        tuning: NoxTuning,
    ) -> Result<Self, ConfigError> {
        tuning.validate()?;
        let engine = GasIndexEngine::try_new(AlgorithmKind::Nox, sampling_interval, tuning.into())?;
        Ok(Self { engine })
    }

    /// Resets all internal estimator and filter states while preserving the
    /// configured sampling interval and tuning parameters.
    ///
    /// Call this when resuming operation after a measurement interruption.
    #[inline]
    pub fn reset(&mut self) {
        self.engine.reset();
    }

    /// Processes a single raw `SRAW_NOX` tick reading from an SGP41 sensor.
    ///
    /// Returns `None` during the initial 45-second sensor blackout period, and
    /// `Some(index)` in the range `1..=500` afterwards.
    #[inline]
    pub fn process(&mut self, sraw: u16) -> Option<u16> {
        self.engine.process(sraw)
    }

    /// Returns the configured sampling interval.
    #[inline]
    #[must_use]
    pub fn sampling_interval(&self) -> Duration {
        self.engine.sampling_interval()
    }

    /// Returns the active NOx tuning parameters.
    #[inline]
    #[must_use]
    pub fn tuning(&self) -> NoxTuning {
        let t = self.engine.raw_tuning();
        NoxTuning {
            index_offset: t.index_offset,
            learning_time_offset_hours: t.learning_time_offset_hours,
            gating_max_duration_minutes: t.gating_max_duration_minutes,
            gain_factor: t.gain_factor,
        }
    }
}
