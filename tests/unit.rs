use core::time::Duration;

use sgp4x_gas_index_algorithm::{
    ConfigError, DEFAULT_SAMPLING_INTERVAL, Fix16, FixedNoxAlgorithm, FixedVocAlgorithm,
    MAX_SAMPLING_INTERVAL, NoxTuning, VocState, VocTuning,
};

#[cfg(any(feature = "std", feature = "libm"))]
use sgp4x_gas_index_algorithm::{FloatNoxAlgorithm, FloatVocAlgorithm};

#[test]
fn voc_tuning_validation_boundaries() {
    assert!(VocTuning::default().validate().is_ok());

    assert_eq!(
        VocTuning {
            index_offset: 0,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::IndexOffsetOutOfRange(0))
    );
    assert_eq!(
        VocTuning {
            index_offset: 251,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::IndexOffsetOutOfRange(251))
    );

    assert_eq!(
        VocTuning {
            learning_time_offset_hours: 0,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::LearningTimeOffsetOutOfRange(0))
    );
    assert_eq!(
        VocTuning {
            learning_time_offset_hours: 1001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::LearningTimeOffsetOutOfRange(1001))
    );

    assert_eq!(
        VocTuning {
            learning_time_gain_hours: 0,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::LearningTimeGainOutOfRange(0))
    );
    assert_eq!(
        VocTuning {
            learning_time_gain_hours: 1001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::LearningTimeGainOutOfRange(1001))
    );

    assert!(
        VocTuning {
            gating_max_duration_minutes: 0,
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
    assert_eq!(
        VocTuning {
            gating_max_duration_minutes: 3001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::GatingMaxDurationOutOfRange(3001))
    );

    assert_eq!(
        VocTuning {
            std_initial: 9,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::StdInitialOutOfRange(9))
    );
    assert_eq!(
        VocTuning {
            std_initial: 5001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::StdInitialOutOfRange(5001))
    );

    assert_eq!(
        VocTuning {
            gain_factor: 0,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::GainFactorOutOfRange(0))
    );
    assert_eq!(
        VocTuning {
            gain_factor: 1001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::GainFactorOutOfRange(1001))
    );
}

#[test]
fn nox_tuning_validation_boundaries() {
    assert!(NoxTuning::default().validate().is_ok());

    assert_eq!(
        NoxTuning {
            index_offset: 0,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::IndexOffsetOutOfRange(0))
    );
    assert_eq!(
        NoxTuning {
            learning_time_offset_hours: 1001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::LearningTimeOffsetOutOfRange(1001))
    );
    assert_eq!(
        NoxTuning {
            gating_max_duration_minutes: 3001,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::GatingMaxDurationOutOfRange(3001))
    );
    assert_eq!(
        NoxTuning {
            gain_factor: 0,
            ..Default::default()
        }
        .validate(),
        Err(ConfigError::GainFactorOutOfRange(0))
    );
}

#[test]
fn sampling_interval_validation() {
    assert_eq!(
        FixedVocAlgorithm::try_with_config(Duration::ZERO, VocTuning::default()).unwrap_err(),
        ConfigError::InvalidSamplingInterval(Duration::ZERO)
    );

    let too_large = MAX_SAMPLING_INTERVAL + Duration::from_secs(1);
    assert_eq!(
        FixedNoxAlgorithm::try_with_config(too_large, NoxTuning::default()).unwrap_err(),
        ConfigError::InvalidSamplingInterval(too_large)
    );

    // 1 ns rounds to 0 in Q16.16 (resolution ~15.26 us) and must be rejected.
    let sub_tick = Duration::from_nanos(1);
    assert_eq!(
        FixedVocAlgorithm::try_with_config(sub_tick, VocTuning::default()).unwrap_err(),
        ConfigError::InvalidSamplingInterval(sub_tick)
    );

    let ok_10s =
        FixedVocAlgorithm::try_with_config(Duration::from_secs(10), VocTuning::default()).unwrap();
    assert_eq!(ok_10s.sampling_interval(), Duration::from_secs(10));
}

#[test]
fn blackout_duration_matches_sampling_interval() {
    // At 1 s interval: uptime starts at 0 and increments while <= 45, so 46
    // samples return None (uptime 0..=45) and sample 47 returns Some.
    let mut voc_1s = FixedVocAlgorithm::new();
    for i in 0..46 {
        assert_eq!(
            voc_1s.process(30_000),
            None,
            "sample {i} should be blackout"
        );
    }
    assert!(voc_1s.process(30_000).is_some());

    // At 10 s interval: uptime 0, 10, 20, 30, 40 are <= 45 (5 samples),
    // uptime 50 > 45 (6th sample returns Some).
    let mut voc_10s =
        FixedVocAlgorithm::try_with_config(Duration::from_secs(10), VocTuning::default()).unwrap();
    for i in 0..5 {
        assert_eq!(
            voc_10s.process(30_000),
            None,
            "10s sample {i} should be blackout"
        );
    }
    assert!(voc_10s.process(30_000).is_some());
}

#[test]
fn reset_preserves_config_and_restarts_blackout() {
    let custom_tuning = VocTuning {
        index_offset: 120,
        learning_time_offset_hours: 24,
        ..Default::default()
    };
    let mut voc =
        FixedVocAlgorithm::try_with_config(Duration::from_secs(2), custom_tuning).unwrap();

    for _ in 0..100 {
        let _ = voc.process(31_000);
    }
    assert!(voc.process(31_000).is_some());

    voc.reset();
    assert_eq!(voc.sampling_interval(), Duration::from_secs(2));
    assert_eq!(voc.tuning(), custom_tuning);
    assert_eq!(voc.process(31_000), None);
}

#[test]
fn voc_state_byte_roundtrip() {
    let state = VocState::from_raw(Fix16::from_raw(0x1234_5678), Fix16::from_raw(-0x0010_2030));
    let bytes = state.to_le_bytes();
    let decoded = VocState::<Fix16>::from_le_bytes(bytes);
    assert_eq!(state, decoded);

    #[cfg(any(feature = "std", feature = "libm"))]
    {
        let fstate = VocState::from_raw(12_345.5_f32, 67.25_f32);
        let fbytes = fstate.to_le_bytes();
        let fdecoded = VocState::<f32>::from_le_bytes(fbytes);
        assert_eq!(fstate, fdecoded);
    }
}

#[test]
fn public_types_are_send_sync_and_eq_hash() {
    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_eq_hash<T: Eq + core::hash::Hash>() {}

    assert_send_sync::<Fix16>();
    assert_send_sync::<VocTuning>();
    assert_send_sync::<NoxTuning>();
    assert_send_sync::<ConfigError>();
    assert_send_sync::<VocState<Fix16>>();
    assert_send_sync::<FixedVocAlgorithm>();
    assert_send_sync::<FixedNoxAlgorithm>();

    assert_eq_hash::<Fix16>();
    assert_eq_hash::<VocTuning>();
    assert_eq_hash::<NoxTuning>();
    assert_eq_hash::<ConfigError>();
    assert_eq_hash::<VocState<Fix16>>();

    #[cfg(any(feature = "std", feature = "libm"))]
    {
        assert_send_sync::<VocState<f32>>();
        assert_send_sync::<FloatVocAlgorithm>();
        assert_send_sync::<FloatNoxAlgorithm>();
    }
}

#[cfg(any(feature = "std", feature = "libm"))]
#[test]
fn float_and_fixed_agree_closely_on_voc_and_nox_10s() {
    let interval = Duration::from_secs(10);
    let mut voc_f = FloatVocAlgorithm::try_with_config(interval, VocTuning::default()).unwrap();
    let mut voc_q = FixedVocAlgorithm::try_with_config(interval, VocTuning::default()).unwrap();

    let mut nox_f = FloatNoxAlgorithm::try_with_config(interval, NoxTuning::default()).unwrap();
    let mut nox_q = FixedNoxAlgorithm::try_with_config(interval, NoxTuning::default()).unwrap();

    for step in 0..500u16 {
        let sraw_voc = if (100..200).contains(&step) {
            27_000
        } else {
            31_000
        };
        let sraw_nox = if (150..250).contains(&step) {
            19_000
        } else {
            16_000
        };

        let vf = voc_f.process(sraw_voc);
        let vq = voc_q.process(sraw_voc);
        assert_eq!(vf.is_some(), vq.is_some());
        if let (Some(a), Some(b)) = (vf, vq) {
            assert!(
                a.abs_diff(b) <= 3,
                "VOC 10s step {step}: float={a}, fix16={b}"
            );
        }

        let nf = nox_f.process(sraw_nox);
        let nq = nox_q.process(sraw_nox);
        assert_eq!(nf.is_some(), nq.is_some());
        if let (Some(a), Some(b)) = (nf, nq) {
            assert!(
                a.abs_diff(b) <= 3,
                "NOx 10s step {step}: float={a}, fix16={b}"
            );
        }
    }
}

#[test]
fn default_constructors_match_documented_defaults() {
    let voc = FixedVocAlgorithm::default();
    assert_eq!(voc.sampling_interval(), DEFAULT_SAMPLING_INTERVAL);
    assert_eq!(voc.tuning(), VocTuning::default());

    let nox = FixedNoxAlgorithm::default();
    assert_eq!(nox.sampling_interval(), DEFAULT_SAMPLING_INTERVAL);
    assert_eq!(nox.tuning(), NoxTuning::default());
}

#[test]
fn fix16_extreme_valid_tuning_and_intervals_do_not_overflow() {
    // High gain_factor (1000) and low std_initial (10) previously overflowed
    // Q16.16 in MoxModel and SigmoidScaled even on normal clean-air readings.
    let extreme_voc = VocTuning {
        index_offset: 250,
        learning_time_offset_hours: 1,
        learning_time_gain_hours: 1,
        gating_max_duration_minutes: 3000,
        std_initial: 10,
        gain_factor: 1000,
    };
    let mut voc_1s = FixedVocAlgorithm::try_with_config(Duration::from_secs(1), extreme_voc)
        .expect("valid extreme VOC tuning");
    for _ in 0..46 {
        assert_eq!(voc_1s.process(30_000), None);
    }
    // First post-blackout sample has sraw_mean == 0 -> large negative normalized MOx value;
    // must saturate cleanly toward low VOC index rather than wrapping positive to 500.
    let first = voc_1s.process(30_000).unwrap();
    assert!(
        first <= 250,
        "expected low/baseline index on first sample, got {first}"
    );

    for &sraw in &[55_000u16, 20_001, 65_000, 0, 52_767, 20_001, 30_000] {
        for _ in 0..20 {
            let idx = voc_1s.process(sraw).unwrap();
            assert!((1..=500).contains(&idx));
        }
    }

    // Maximum 1-hour sampling interval with maximum initial std (5000) and full-scale swings.
    let wide_voc = VocTuning {
        index_offset: 1,
        learning_time_offset_hours: 1,
        learning_time_gain_hours: 1,
        gating_max_duration_minutes: 0,
        std_initial: 5000,
        gain_factor: 1000,
    };
    let mut voc_1h = FixedVocAlgorithm::try_with_config(MAX_SAMPLING_INTERVAL, wide_voc).unwrap();
    assert_eq!(voc_1h.process(30_000), None);
    for &sraw in &[52_767u16, 20_001, 52_767, 20_001, 31_000] {
        let idx = voc_1h.process(sraw).unwrap();
        assert!((1..=500).contains(&idx));
    }

    let extreme_nox = NoxTuning {
        index_offset: 250,
        learning_time_offset_hours: 1,
        gating_max_duration_minutes: 3000,
        gain_factor: 1000,
    };
    let mut nox_1h =
        FixedNoxAlgorithm::try_with_config(MAX_SAMPLING_INTERVAL, extreme_nox).unwrap();
    assert_eq!(nox_1h.process(16_000), None);
    for &sraw in &[42_767u16, 10_001, 42_767, 10_001, 16_000] {
        let idx = nox_1h.process(sraw).unwrap();
        assert!((1..=500).contains(&idx));
    }
}

#[cfg(any(feature = "std", feature = "libm"))]
#[test]
fn float_and_fixed_agree_under_extreme_gain_and_large_intervals() {
    let tuning = VocTuning {
        index_offset: 100,
        learning_time_offset_hours: 1,
        learning_time_gain_hours: 1,
        gating_max_duration_minutes: 180,
        std_initial: 10,
        gain_factor: 1000,
    };

    for interval in [
        Duration::from_secs(1),
        Duration::from_secs(10),
        MAX_SAMPLING_INTERVAL,
    ] {
        let mut voc_f = FloatVocAlgorithm::try_with_config(interval, tuning).unwrap();
        let mut voc_q = FixedVocAlgorithm::try_with_config(interval, tuning).unwrap();

        let sequence = [30_000u16, 52_767, 20_001, 35_000, 24_000, 31_000];
        for step in 0..120usize {
            let sraw = sequence[step % sequence.len()];
            let vf = voc_f.process(sraw);
            let vq = voc_q.process(sraw);
            assert_eq!(vf.is_some(), vq.is_some());
            if let (Some(a), Some(b)) = (vf, vq) {
                assert!(
                    a.abs_diff(b) <= 5,
                    "interval={interval:?} step={step} sraw={sraw}: float={a}, fix16={b}"
                );
            }
        }
    }
}

#[cfg(feature = "serde")]
#[test]
fn serde_traits_implemented() {
    fn assert_serde<T: serde::Serialize + for<'de> serde::Deserialize<'de>>() {}
    assert_serde::<Fix16>();
    assert_serde::<VocTuning>();
    assert_serde::<NoxTuning>();
    assert_serde::<VocState<Fix16>>();
    #[cfg(any(feature = "std", feature = "libm"))]
    assert_serde::<VocState<f32>>();
}

#[cfg(feature = "defmt")]
#[test]
fn defmt_traits_implemented() {
    fn assert_defmt<T: defmt::Format>() {}
    assert_defmt::<Fix16>();
    assert_defmt::<VocTuning>();
    assert_defmt::<NoxTuning>();
    assert_defmt::<ConfigError>();
    assert_defmt::<VocState<Fix16>>();
    #[cfg(any(feature = "std", feature = "libm"))]
    assert_defmt::<VocState<f32>>();
}
