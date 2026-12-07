//! Tuning parameters, sampling interval defaults, and validation errors.

use core::fmt;
use core::time::Duration;

/// Default sampling interval (`1 s`), matching the standard SGP40/SGP41 readout rate.
pub const DEFAULT_SAMPLING_INTERVAL: Duration = Duration::from_secs(1);

/// Maximum supported sampling interval (`3600 s`).
///
/// Sensirion validates the algorithm at `1 s` and `10 s` (low-power mode).
/// Intervals above 1 hour are rejected to prevent fixed-point overflow and
/// meaningless baseline adaptation.
pub const MAX_SAMPLING_INTERVAL: Duration = Duration::from_secs(3600);

/// Valid range for `index_offset` (`1..=250`).
pub const INDEX_OFFSET_RANGE: core::ops::RangeInclusive<u16> = 1..=250;
/// Valid range for `learning_time_offset_hours` (`1..=1000`).
pub const LEARNING_TIME_OFFSET_HOURS_RANGE: core::ops::RangeInclusive<u16> = 1..=1000;
/// Valid range for `learning_time_gain_hours` (`1..=1000`).
pub const LEARNING_TIME_GAIN_HOURS_RANGE: core::ops::RangeInclusive<u16> = 1..=1000;
/// Valid range for `gating_max_duration_minutes` (`0..=3000`, where `0` disables gating).
pub const GATING_MAX_DURATION_MINUTES_RANGE: core::ops::RangeInclusive<u16> = 0..=3000;
/// Valid range for `std_initial` (`10..=5000`).
pub const STD_INITIAL_RANGE: core::ops::RangeInclusive<u16> = 10..=5000;
/// Valid range for `gain_factor` (`1..=1000`).
pub const GAIN_FACTOR_RANGE: core::ops::RangeInclusive<u16> = 1..=1000;

/// Configuration validation error returned by `try_with_config` constructors.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[non_exhaustive]
pub enum ConfigError {
    /// Sampling interval is zero, exceeds [`MAX_SAMPLING_INTERVAL`], or rounds
    /// to zero in the selected [`crate::Scalar`] backend.
    InvalidSamplingInterval(Duration),
    /// `index_offset` is outside `1..=250`.
    IndexOffsetOutOfRange(u16),
    /// `learning_time_offset_hours` is outside `1..=1000`.
    LearningTimeOffsetOutOfRange(u16),
    /// `learning_time_gain_hours` is outside `1..=1000`.
    LearningTimeGainOutOfRange(u16),
    /// `gating_max_duration_minutes` is outside `0..=3000`.
    GatingMaxDurationOutOfRange(u16),
    /// `std_initial` is outside `10..=5000`.
    StdInitialOutOfRange(u16),
    /// `gain_factor` is outside `1..=1000`.
    GainFactorOutOfRange(u16),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSamplingInterval(d) => write!(
                f,
                "invalid sampling interval {d:?}: must be non-zero and at most {MAX_SAMPLING_INTERVAL:?}"
            ),
            Self::IndexOffsetOutOfRange(v) => {
                write!(f, "index_offset {v} out of range 1..=250")
            }
            Self::LearningTimeOffsetOutOfRange(v) => {
                write!(f, "learning_time_offset_hours {v} out of range 1..=1000")
            }
            Self::LearningTimeGainOutOfRange(v) => {
                write!(f, "learning_time_gain_hours {v} out of range 1..=1000")
            }
            Self::GatingMaxDurationOutOfRange(v) => {
                write!(f, "gating_max_duration_minutes {v} out of range 0..=3000")
            }
            Self::StdInitialOutOfRange(v) => {
                write!(f, "std_initial {v} out of range 10..=5000")
            }
            Self::GainFactorOutOfRange(v) => {
                write!(f, "gain_factor {v} out of range 1..=1000")
            }
        }
    }
}

impl core::error::Error for ConfigError {}

/// Tuning parameters for [`crate::VocAlgorithm`].
///
/// Use [`Default::default`] for Sensirion's recommended VOC defaults and
/// override only the fields you need:
///
/// ```
/// use sgp4x_gas_index_algorithm::VocTuning;
///
/// let tuning = VocTuning {
///     index_offset: 120,
///     ..VocTuning::default()
/// };
/// assert_eq!(tuning.index_offset, 120);
/// assert_eq!(tuning.gain_factor, 230);
/// ```
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct VocTuning {
    /// VOC index representing typical (average) conditions. Range `1..=250`,
    /// default `100`.
    pub index_offset: u16,
    /// Time constant of the long-term offset estimator in hours. Past events
    /// decay after roughly twice this duration. Range `1..=1000`, default `12`.
    pub learning_time_offset_hours: u16,
    /// Time constant of the long-term gain estimator in hours. Past events
    /// decay after roughly twice this duration. Range `1..=1000`, default `12`.
    pub learning_time_gain_hours: u16,
    /// Maximum duration of estimator gating during high VOC events in minutes.
    /// `0` disables gating; range `0..=3000`, default `180`.
    pub gating_max_duration_minutes: u16,
    /// Initial estimate for standard deviation. Lower values boost events
    /// during initial learning at the cost of higher device-to-device spread.
    /// Range `10..=5000`, default `50`.
    pub std_initial: u16,
    /// Gain scaling factor applied when computing the gas index. Range
    /// `1..=1000`, default `230`.
    pub gain_factor: u16,
}

impl Default for VocTuning {
    #[inline]
    fn default() -> Self {
        Self {
            index_offset: 100,
            learning_time_offset_hours: 12,
            learning_time_gain_hours: 12,
            gating_max_duration_minutes: 180,
            std_initial: 50,
            gain_factor: 230,
        }
    }
}

impl VocTuning {
    /// Validates that every tuning parameter lies within Sensirion's documented bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if any field falls outside its documented range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !INDEX_OFFSET_RANGE.contains(&self.index_offset) {
            return Err(ConfigError::IndexOffsetOutOfRange(self.index_offset));
        }
        if !LEARNING_TIME_OFFSET_HOURS_RANGE.contains(&self.learning_time_offset_hours) {
            return Err(ConfigError::LearningTimeOffsetOutOfRange(
                self.learning_time_offset_hours,
            ));
        }
        if !LEARNING_TIME_GAIN_HOURS_RANGE.contains(&self.learning_time_gain_hours) {
            return Err(ConfigError::LearningTimeGainOutOfRange(
                self.learning_time_gain_hours,
            ));
        }
        if !GATING_MAX_DURATION_MINUTES_RANGE.contains(&self.gating_max_duration_minutes) {
            return Err(ConfigError::GatingMaxDurationOutOfRange(
                self.gating_max_duration_minutes,
            ));
        }
        if !STD_INITIAL_RANGE.contains(&self.std_initial) {
            return Err(ConfigError::StdInitialOutOfRange(self.std_initial));
        }
        if !GAIN_FACTOR_RANGE.contains(&self.gain_factor) {
            return Err(ConfigError::GainFactorOutOfRange(self.gain_factor));
        }
        Ok(())
    }
}

/// Tuning parameters for [`crate::NoxAlgorithm`].
///
/// Unlike [`VocTuning`], this struct omits `learning_time_gain_hours` and
/// `std_initial`, which Sensirion specifies as unused for the NOx algorithm.
///
/// ```
/// use sgp4x_gas_index_algorithm::NoxTuning;
///
/// let tuning = NoxTuning {
///     gating_max_duration_minutes: 360,
///     ..NoxTuning::default()
/// };
/// assert_eq!(tuning.index_offset, 1);
/// assert_eq!(tuning.gating_max_duration_minutes, 360);
/// ```
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct NoxTuning {
    /// NOx index representing typical (average) conditions. Range `1..=250`,
    /// default `1`.
    pub index_offset: u16,
    /// Time constant of the long-term offset estimator in hours. Past events
    /// decay after roughly twice this duration. Range `1..=1000`, default `12`.
    pub learning_time_offset_hours: u16,
    /// Maximum duration of estimator gating during high NOx events in minutes.
    /// `0` disables gating; range `0..=3000`, default `720`.
    pub gating_max_duration_minutes: u16,
    /// Gain scaling factor applied when computing the gas index. Range
    /// `1..=1000`, default `230`.
    pub gain_factor: u16,
}

impl Default for NoxTuning {
    #[inline]
    fn default() -> Self {
        Self {
            index_offset: 1,
            learning_time_offset_hours: 12,
            gating_max_duration_minutes: 720,
            gain_factor: 230,
        }
    }
}

impl NoxTuning {
    /// Validates that every tuning parameter lies within Sensirion's documented bounds.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if any field falls outside its documented range.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !INDEX_OFFSET_RANGE.contains(&self.index_offset) {
            return Err(ConfigError::IndexOffsetOutOfRange(self.index_offset));
        }
        if !LEARNING_TIME_OFFSET_HOURS_RANGE.contains(&self.learning_time_offset_hours) {
            return Err(ConfigError::LearningTimeOffsetOutOfRange(
                self.learning_time_offset_hours,
            ));
        }
        if !GATING_MAX_DURATION_MINUTES_RANGE.contains(&self.gating_max_duration_minutes) {
            return Err(ConfigError::GatingMaxDurationOutOfRange(
                self.gating_max_duration_minutes,
            ));
        }
        if !GAIN_FACTOR_RANGE.contains(&self.gain_factor) {
            return Err(ConfigError::GainFactorOutOfRange(self.gain_factor));
        }
        Ok(())
    }
}

/// Internal unified tuning snapshot passed into the shared engine.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct RawTuning {
    pub index_offset: u16,
    pub learning_time_offset_hours: u16,
    pub learning_time_gain_hours: u16,
    pub gating_max_duration_minutes: u16,
    pub std_initial: u16,
    pub gain_factor: u16,
}

impl From<VocTuning> for RawTuning {
    #[inline]
    fn from(t: VocTuning) -> Self {
        Self {
            index_offset: t.index_offset,
            learning_time_offset_hours: t.learning_time_offset_hours,
            learning_time_gain_hours: t.learning_time_gain_hours,
            gating_max_duration_minutes: t.gating_max_duration_minutes,
            std_initial: t.std_initial,
            gain_factor: t.gain_factor,
        }
    }
}

impl From<NoxTuning> for RawTuning {
    #[inline]
    fn from(t: NoxTuning) -> Self {
        Self {
            index_offset: t.index_offset,
            learning_time_offset_hours: t.learning_time_offset_hours,
            learning_time_gain_hours: 12,
            gating_max_duration_minutes: t.gating_max_duration_minutes,
            std_initial: 50,
            gain_factor: t.gain_factor,
        }
    }
}
