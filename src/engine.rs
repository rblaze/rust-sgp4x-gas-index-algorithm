//! Shared generic implementation of Sensirion's Gas Index Algorithm.

use core::time::Duration;

use crate::config::{ConfigError, MAX_SAMPLING_INTERVAL, RawTuning};
use crate::scalar::Scalar;

const VOC_SRAW_MINIMUM: i32 = 20_000;
const NOX_SRAW_MINIMUM: i32 = 10_000;
const SRAW_MAX_VALID: i32 = 65_000;
const SRAW_OFFSET_MAX: i32 = 32_767;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum AlgorithmKind {
    Voc,
    Nox,
}

/// Evaluates `1 / (1 + exp(k * (sample - x0)))` with saturation outside `[-50, 50]`.
#[inline]
fn eval_sigmoid<B: Scalar>(sample: B, x0: B, k: B) -> B {
    let x = k * (sample - x0);
    if x < B::NEG_FIFTY {
        B::ONE
    } else if x >= B::SIGMOID_MAX_X {
        B::ZERO
    } else {
        B::ONE / (B::ONE + x.exp())
    }
}

/// Recursive exponentially-weighted mean and standard deviation estimator with
/// adaptive initial learning and high-gas gating.
#[derive(Copy, Clone, Debug)]
struct MeanVarianceEstimator<B: Scalar> {
    initialized: bool,
    mean: B,
    sraw_offset: B,
    std: B,
    gamma_mean_base: B,
    gamma_variance_base: B,
    gamma_initial_mean: B,
    gamma_initial_variance: B,
    gamma_mean: B,
    gamma_variance: B,
    uptime_gamma: B,
    uptime_gating: B,
    gating_duration_minutes: B,
    init_duration_mean: B,
    init_duration_variance: B,
    gating_threshold: B,
    sampling_interval_minutes: B,
}

impl<B: Scalar> MeanVarianceEstimator<B> {
    fn new(kind: AlgorithmKind, sampling_interval: B, tuning: RawTuning) -> Self {
        let (init_duration_mean, init_duration_variance, gating_threshold, tau_initial_mean) =
            match kind {
                AlgorithmKind::Voc => (
                    B::INIT_DURATION_MEAN_VOC,
                    B::INIT_DURATION_VARIANCE_VOC,
                    B::GATING_THRESHOLD_VOC,
                    B::TAU_INITIAL_MEAN_VOC,
                ),
                AlgorithmKind::Nox => (
                    B::INIT_DURATION_MEAN_NOX,
                    B::INIT_DURATION_VARIANCE_NOX,
                    B::GATING_THRESHOLD_NOX,
                    B::TAU_INITIAL_MEAN_NOX,
                ),
            };

        let tau_mean_hours = B::from_i32(i32::from(tuning.learning_time_offset_hours));
        let tau_variance_hours = B::from_i32(i32::from(tuning.learning_time_gain_hours));
        let sraw_std_initial = B::from_i32(i32::from(tuning.std_initial));

        let dt_hours = sampling_interval / B::SECONDS_PER_HOUR;
        let gamma_mean_num =
            B::GAMMA_MEAN_TOTAL_SCALING.mul_div_positive(sampling_interval, B::SECONDS_PER_HOUR);
        let gamma_mean_base = gamma_mean_num / (tau_mean_hours + dt_hours);

        let gamma_variance_num =
            B::GAMMA_SCALING.mul_div_positive(sampling_interval, B::SECONDS_PER_HOUR);
        let gamma_variance_base = gamma_variance_num / (tau_variance_hours + dt_hours);

        let gamma_initial_mean = B::GAMMA_MEAN_TOTAL_SCALING
            .mul_div_positive(sampling_interval, tau_initial_mean + sampling_interval);
        let gamma_initial_variance = B::GAMMA_SCALING.mul_div_positive(
            sampling_interval,
            B::TAU_INITIAL_VARIANCE + sampling_interval,
        );

        let sampling_interval_minutes = sampling_interval / B::SIXTY;

        Self {
            initialized: false,
            mean: B::ZERO,
            sraw_offset: B::ZERO,
            std: sraw_std_initial,
            gamma_mean_base,
            gamma_variance_base,
            gamma_initial_mean,
            gamma_initial_variance,
            gamma_mean: B::ZERO,
            gamma_variance: B::ZERO,
            uptime_gamma: B::ZERO,
            uptime_gating: B::ZERO,
            gating_duration_minutes: B::ZERO,
            init_duration_mean,
            init_duration_variance,
            gating_threshold,
            sampling_interval_minutes,
        }
    }

    #[inline]
    fn set_states(&mut self, mean: B, std: B, uptime_gamma: B) {
        self.mean = mean;
        self.std = std;
        self.uptime_gamma = uptime_gamma;
        self.initialized = true;
    }

    #[inline]
    fn std(&self) -> B {
        self.std
    }

    #[inline]
    fn mean(&self) -> B {
        self.mean + self.sraw_offset
    }

    #[inline]
    fn is_initialized(&self) -> bool {
        self.initialized
    }

    fn calculate_gamma(
        &mut self,
        gas_index: B,
        sampling_interval: B,
        gating_max_duration_minutes: B,
    ) {
        let uptime_limit = B::UPTIME_CAP_MAX - sampling_interval;
        if self.uptime_gamma < uptime_limit {
            self.uptime_gamma += sampling_interval;
        }
        if self.uptime_gating < uptime_limit {
            self.uptime_gating += sampling_interval;
        }

        let sigmoid_gamma_mean = eval_sigmoid(
            self.uptime_gamma,
            self.init_duration_mean,
            B::INIT_TRANSITION_MEAN,
        );
        let gamma_mean = self.gamma_mean_base
            + (self.gamma_initial_mean - self.gamma_mean_base) * sigmoid_gamma_mean;

        let gating_threshold_mean = self.gating_threshold
            + (B::GATING_THRESHOLD_INITIAL - self.gating_threshold)
                * eval_sigmoid(
                    self.uptime_gating,
                    self.init_duration_mean,
                    B::INIT_TRANSITION_MEAN,
                );
        let sigmoid_gating_mean = eval_sigmoid(
            gas_index,
            gating_threshold_mean,
            B::GATING_THRESHOLD_TRANSITION,
        );
        self.gamma_mean = sigmoid_gating_mean * gamma_mean;

        let sigmoid_gamma_variance = eval_sigmoid(
            self.uptime_gamma,
            self.init_duration_variance,
            B::INIT_TRANSITION_VARIANCE,
        );
        let gamma_variance = self.gamma_variance_base
            + (self.gamma_initial_variance - self.gamma_variance_base)
                * (sigmoid_gamma_variance - sigmoid_gamma_mean);

        let gating_threshold_variance = self.gating_threshold
            + (B::GATING_THRESHOLD_INITIAL - self.gating_threshold)
                * eval_sigmoid(
                    self.uptime_gating,
                    self.init_duration_variance,
                    B::INIT_TRANSITION_VARIANCE,
                );
        let sigmoid_gating_variance = eval_sigmoid(
            gas_index,
            gating_threshold_variance,
            B::GATING_THRESHOLD_TRANSITION,
        );
        self.gamma_variance = sigmoid_gating_variance * gamma_variance;

        let gating_step = self.sampling_interval_minutes
            * ((B::ONE - sigmoid_gating_mean) * B::ONE_PLUS_GATING_MAX_RATIO - B::GATING_MAX_RATIO);
        self.gating_duration_minutes = self.gating_duration_minutes.saturating_add(gating_step);
        if self.gating_duration_minutes < B::ZERO {
            self.gating_duration_minutes = B::ZERO;
        }
        if self.gating_duration_minutes > gating_max_duration_minutes {
            self.uptime_gating = B::ZERO;
        }
    }

    fn process(
        &mut self,
        sraw: B,
        gas_index: B,
        sampling_interval: B,
        gating_max_duration_minutes: B,
    ) {
        if !self.initialized {
            self.initialized = true;
            self.sraw_offset = sraw;
            self.mean = B::ZERO;
            return;
        }

        if self.mean >= B::HUNDRED || self.mean <= B::NEG_HUNDRED {
            self.sraw_offset = self.sraw_offset.saturating_add(self.mean);
            self.mean = B::ZERO;
        }

        let sraw_shifted = sraw.saturating_sub(self.sraw_offset);
        self.calculate_gamma(gas_index, sampling_interval, gating_max_duration_minutes);

        let delta_sgp = sraw_shifted.saturating_sub(self.mean) / B::GAMMA_SCALING;
        let abs_delta = delta_sgp.abs();
        let c = self.std.saturating_add(B::variance_delta_for_scaling(
            abs_delta,
            self.gamma_variance,
        ));

        let additional_scaling = if c > B::C_1440 {
            let ratio = c / B::C_1440;
            ratio.saturating_mul(ratio)
        } else {
            B::ONE
        };

        let std_factor_a = additional_scaling
            .saturating_mul(B::GAMMA_SCALING - self.gamma_variance)
            .sqrt();
        let std_term_1 = self
            .std
            .saturating_mul(self.std / B::GAMMA_SCALING.saturating_mul(additional_scaling));
        let std_term_2 = ((self.gamma_variance.saturating_mul(delta_sgp)) / additional_scaling)
            .saturating_mul(delta_sgp);
        self.std = std_factor_a.saturating_mul(std_term_1.saturating_add(std_term_2).sqrt());

        self.mean = self
            .mean
            .saturating_add(self.gamma_mean.mul_div_8(delta_sgp));
    }
}

/// Linear MOx sensor normalization model.
#[derive(Copy, Clone, Debug)]
struct MoxModel<B: Scalar> {
    sraw_std: B,
    sraw_mean: B,
}

impl<B: Scalar> MoxModel<B> {
    #[inline]
    fn new(sraw_std: B, sraw_mean: B) -> Self {
        Self {
            sraw_std,
            sraw_mean,
        }
    }

    #[inline]
    fn set_parameters(&mut self, sraw_std: B, sraw_mean: B) {
        self.sraw_std = sraw_std;
        self.sraw_mean = sraw_mean;
    }

    #[inline]
    fn process(&self, kind: AlgorithmKind, sraw: B, index_gain: B) -> B {
        let diff = sraw.saturating_sub(self.sraw_mean);
        let denom = match kind {
            AlgorithmKind::Nox => B::SRAW_STD_NOX,
            AlgorithmKind::Voc => -(self.sraw_std.saturating_add(B::SRAW_STD_BONUS_VOC)),
        };
        (diff / denom).saturating_mul(index_gain)
    }
}

/// Scaled sigmoid mapping normalized MOx signal to the `1..=500` gas index range.
#[derive(Copy, Clone, Debug)]
struct SigmoidScaled<B: Scalar> {
    x0: B,
    k: B,
    offset_default: B,
}

impl<B: Scalar> SigmoidScaled<B> {
    #[inline]
    fn new(kind: AlgorithmKind) -> Self {
        match kind {
            AlgorithmKind::Voc => Self {
                x0: B::SIGMOID_X0_VOC,
                k: B::SIGMOID_K_VOC,
                offset_default: B::VOC_INDEX_OFFSET_DEFAULT,
            },
            AlgorithmKind::Nox => Self {
                x0: B::SIGMOID_X0_NOX,
                k: B::SIGMOID_K_NOX,
                offset_default: B::NOX_INDEX_OFFSET_DEFAULT,
            },
        }
    }

    fn process(&self, sample: B, index_offset: B) -> B {
        let x = self.k.saturating_mul(sample.saturating_sub(self.x0));
        if x < B::NEG_FIFTY {
            B::SIGMOID_L
        } else if x >= B::SIGMOID_MAX_X {
            B::ZERO
        } else if sample >= B::ZERO {
            let shift = if self.offset_default == B::ONE {
                B::SIGMOID_NOX_SHIFT_SCALE * (B::ONE - index_offset)
            } else {
                (B::SIGMOID_L - B::FIVE * index_offset) / B::FOUR
            };
            (B::SIGMOID_L + shift) / (B::ONE + x.exp()) - shift
        } else {
            (index_offset / self.offset_default) * (B::SIGMOID_L / (B::ONE + x.exp()))
        }
    }
}

/// Adaptive low-pass filter that reacts quickly to sharp gas transients while
/// smoothing steady-state noise.
#[derive(Copy, Clone, Debug)]
struct AdaptiveLowpass<B: Scalar> {
    a1: B,
    a2: B,
    initialized: bool,
    x1: B,
    x2: B,
    x3: B,
}

impl<B: Scalar> AdaptiveLowpass<B> {
    fn new(sampling_interval: B) -> Self {
        let a1 = B::ONE.mul_div_positive(sampling_interval, B::LP_TAU_FAST + sampling_interval);
        let a2 = B::ONE.mul_div_positive(sampling_interval, B::LP_TAU_SLOW + sampling_interval);
        Self {
            a1,
            a2,
            initialized: false,
            x1: B::ZERO,
            x2: B::ZERO,
            x3: B::ZERO,
        }
    }

    fn process(&mut self, sample: B, sampling_interval: B) -> B {
        if !self.initialized {
            self.x1 = sample;
            self.x2 = sample;
            self.x3 = sample;
            self.initialized = true;
        }

        self.x1 = (B::ONE - self.a1) * self.x1 + self.a1 * sample;
        self.x2 = (B::ONE - self.a2) * self.x2 + self.a2 * sample;

        let abs_delta = (self.x1 - self.x2).abs();
        let f1 = (B::LP_ALPHA * abs_delta).exp();
        let tau_a = B::LP_TAU_DIFF * f1 + B::LP_TAU_FAST;
        let a3 = sampling_interval / (sampling_interval + tau_a);

        self.x3 = (B::ONE - a3) * self.x3 + a3 * sample;
        self.x3
    }
}

/// Core state machine shared by [`crate::VocAlgorithm`] and [`crate::NoxAlgorithm`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct GasIndexEngine<B: Scalar> {
    kind: AlgorithmKind,
    sampling_interval_duration: Duration,
    sampling_interval: B,
    tuning: RawTuning,
    index_offset: B,
    sraw_minimum: i32,
    gating_max_duration_minutes: B,
    index_gain: B,
    uptime: B,
    sraw: B,
    gas_index: B,
    mve: MeanVarianceEstimator<B>,
    mox: MoxModel<B>,
    sigmoid: SigmoidScaled<B>,
    lowpass: AdaptiveLowpass<B>,
}

impl<B: Scalar> GasIndexEngine<B> {
    pub(crate) fn try_new(
        kind: AlgorithmKind,
        sampling_interval_duration: Duration,
        tuning: RawTuning,
    ) -> Result<Self, ConfigError> {
        if sampling_interval_duration.is_zero()
            || sampling_interval_duration > MAX_SAMPLING_INTERVAL
        {
            return Err(ConfigError::InvalidSamplingInterval(
                sampling_interval_duration,
            ));
        }

        let sampling_interval = B::from_duration(sampling_interval_duration).ok_or(
            ConfigError::InvalidSamplingInterval(sampling_interval_duration),
        )?;

        let sraw_minimum = match kind {
            AlgorithmKind::Voc => VOC_SRAW_MINIMUM,
            AlgorithmKind::Nox => NOX_SRAW_MINIMUM,
        };

        let index_offset = B::from_i32(i32::from(tuning.index_offset));
        let gating_max_duration_minutes =
            B::from_i32(i32::from(tuning.gating_max_duration_minutes));
        let index_gain = B::from_i32(i32::from(tuning.gain_factor));

        let mve = MeanVarianceEstimator::new(kind, sampling_interval, tuning);
        let mox = MoxModel::new(mve.std(), mve.mean());
        let sigmoid = SigmoidScaled::new(kind);
        let lowpass = AdaptiveLowpass::new(sampling_interval);

        Ok(Self {
            kind,
            sampling_interval_duration,
            sampling_interval,
            tuning,
            index_offset,
            sraw_minimum,
            gating_max_duration_minutes,
            index_gain,
            uptime: B::ZERO,
            sraw: B::ZERO,
            gas_index: B::ZERO,
            mve,
            mox,
            sigmoid,
            lowpass,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.uptime = B::ZERO;
        self.sraw = B::ZERO;
        self.gas_index = B::ZERO;
        self.mve = MeanVarianceEstimator::new(self.kind, self.sampling_interval, self.tuning);
        self.mox = MoxModel::new(self.mve.std(), self.mve.mean());
        self.sigmoid = SigmoidScaled::new(self.kind);
        self.lowpass = AdaptiveLowpass::new(self.sampling_interval);
    }

    #[inline]
    pub(crate) fn sampling_interval(&self) -> Duration {
        self.sampling_interval_duration
    }

    #[inline]
    pub(crate) fn raw_tuning(&self) -> RawTuning {
        self.tuning
    }

    #[inline]
    pub(crate) fn states(&self) -> (B, B) {
        (self.mve.mean(), self.mve.std())
    }

    #[inline]
    pub(crate) fn set_states(&mut self, state0: B, state1: B) {
        self.mve
            .set_states(state0, state1, B::PERSISTENCE_UPTIME_GAMMA);
        self.mox.set_parameters(self.mve.std(), self.mve.mean());
        self.sraw = state0;
    }

    pub(crate) fn process(&mut self, sraw: u16) -> Option<u16> {
        if self.uptime <= B::INITIAL_BLACKOUT {
            self.uptime += self.sampling_interval;
            return None;
        }

        let sraw_i32 = i32::from(sraw);
        if sraw_i32 > 0 && sraw_i32 < SRAW_MAX_VALID {
            let clamped =
                sraw_i32.clamp(self.sraw_minimum + 1, self.sraw_minimum + SRAW_OFFSET_MAX);
            self.sraw = B::from_i32(clamped - self.sraw_minimum);
        }

        if self.kind == AlgorithmKind::Voc || self.mve.is_initialized() {
            self.gas_index = self.mox.process(self.kind, self.sraw, self.index_gain);
            self.gas_index = self.sigmoid.process(self.gas_index, self.index_offset);
        } else {
            self.gas_index = self.index_offset;
        }

        self.gas_index = self.lowpass.process(self.gas_index, self.sampling_interval);
        if self.gas_index < B::HALF {
            self.gas_index = B::HALF;
        }

        if self.sraw > B::ZERO {
            self.mve.process(
                self.sraw,
                self.gas_index,
                self.sampling_interval,
                self.gating_max_duration_minutes,
            );
            self.mox.set_parameters(self.mve.std(), self.mve.mean());
        }

        let rounded = (self.gas_index + B::HALF).to_i32_trunc();
        Some(rounded as u16)
    }
}
