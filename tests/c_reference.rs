//! Differential tests verifying exact numerical parity against Sensirion's
//! upstream C floating-point and fixed-point reference implementations.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use sgp4x_gas_index_algorithm::{
    Fix16, FixedNoxAlgorithm, FixedVocAlgorithm, NoxTuning, VocState, VocTuning,
};

#[cfg(any(feature = "std", feature = "libm"))]
use sgp4x_gas_index_algorithm::{FloatNoxAlgorithm, FloatVocAlgorithm};

#[cfg(any(feature = "std", feature = "libm"))]
const C_FLOAT_HARNESS: &str = r#"
#include <stdio.h>
#include <stdint.h>
#include "sensirion_gas_index_algorithm.h"

int main(void) {
    int algo_type;
    float sampling_interval;
    int32_t idx_off, lt_off, lt_gain, gate_min, std_init, gain_fac;
    int restore_state;
    float st0_in, st1_in;

    if (scanf("%d %f %d %d %d %d %d %d %d %f %f",
              &algo_type, &sampling_interval,
              &idx_off, &lt_off, &lt_gain, &gate_min, &std_init, &gain_fac,
              &restore_state, &st0_in, &st1_in) != 11) {
        return 1;
    }

    GasIndexAlgorithmParams params;
    GasIndexAlgorithm_init_with_sampling_interval(&params, algo_type, sampling_interval);
    GasIndexAlgorithm_set_tuning_parameters(&params, idx_off, lt_off, lt_gain, gate_min, std_init, gain_fac);
    if (restore_state) {
        GasIndexAlgorithm_set_states(&params, st0_in, st1_in);
    }

    int32_t sraw;
    while (scanf("%d", &sraw) == 1) {
        int32_t gas_index = 0;
        GasIndexAlgorithm_process(&params, sraw, &gas_index);
        printf("%d\n", gas_index);
    }

    float st0 = 0.0f, st1 = 0.0f;
    GasIndexAlgorithm_get_states(&params, &st0, &st1);
    printf("STATE %.9g %.9g\n", st0, st1);
    return 0;
}
"#;

const C_FIXPOINT_HARNESS: &str = r#"
#include <stdio.h>
#include <stdint.h>
#include "sensirion_gas_index_algorithm.h"

int main(void) {
    int algo_type;
    int32_t idx_off, lt_off, lt_gain, gate_min, std_init, gain_fac;
    int restore_state;
    int32_t st0_in, st1_in;

    if (scanf("%d %d %d %d %d %d %d %d %d %d",
              &algo_type,
              &idx_off, &lt_off, &lt_gain, &gate_min, &std_init, &gain_fac,
              &restore_state, &st0_in, &st1_in) != 10) {
        return 1;
    }

    GasIndexAlgorithmParams params;
    GasIndexAlgorithm_init(&params, algo_type);
    GasIndexAlgorithm_set_tuning_parameters(&params, idx_off, lt_off, lt_gain, gate_min, std_init, gain_fac);
    if (restore_state) {
        GasIndexAlgorithm_set_states(&params, st0_in, st1_in);
    }

    int32_t sraw;
    while (scanf("%d", &sraw) == 1) {
        int32_t gas_index = 0;
        GasIndexAlgorithm_process(&params, sraw, &gas_index);
        printf("%d\n", gas_index);
    }

    int32_t st0 = 0, st1 = 0;
    GasIndexAlgorithm_get_states(&params, &st0, &st1);
    printf("STATE %d %d\n", st0, st1);
    return 0;
}
"#;

fn repo_root() -> PathBuf {
    if let Some(dir) = std::env::var_os("SENSIRION_C_REF_DIR") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate lives in workspace subdirectory")
        .to_path_buf()
}

fn compile_c_driver(name: &str, harness_src: &str, c_subdir: &str, link_math: bool) -> PathBuf {
    let out_dir = std::env::temp_dir().join("gas_index_algorithm_c_ref");
    std::fs::create_dir_all(&out_dir).expect("create temp dir");

    let harness_path = out_dir.join(format!("{name}.c"));
    let bin_path = out_dir.join(name);
    std::fs::write(&harness_path, harness_src).expect("write C harness");

    let c_dir = repo_root().join(c_subdir);
    let c_impl = c_dir.join("sensirion_gas_index_algorithm.c");

    let mut cmd = Command::new("gcc");
    cmd.arg("-O2")
        .arg("-I")
        .arg(&c_dir)
        .arg(&harness_path)
        .arg(&c_impl)
        .arg("-o")
        .arg(&bin_path);
    if link_math {
        cmd.arg("-lm");
    }

    let output = cmd.output().expect("invoke gcc");
    assert!(
        output.status.success(),
        "gcc failed for {name}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    bin_path
}

fn c_fixpoint_bin() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        compile_c_driver(
            "c_fixpoint_driver",
            C_FIXPOINT_HARNESS,
            "sensirion_gas_index_algorithm_fixpoint",
            false,
        )
    })
}

#[cfg(any(feature = "std", feature = "libm"))]
fn c_float_bin() -> &'static PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        compile_c_driver(
            "c_float_driver",
            C_FLOAT_HARNESS,
            "sensirion_gas_index_algorithm",
            true,
        )
    })
}

fn run_driver(bin: &PathBuf, header: &str, samples: &[u16]) -> (Vec<i32>, String) {
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn C driver");

    {
        let mut stdin = child.stdin.take().expect("open stdin");
        writeln!(stdin, "{header}").expect("write header");
        for &s in samples {
            writeln!(stdin, "{s}").expect("write sample");
        }
    }

    let output = child.wait_with_output().expect("wait C driver");
    assert!(output.status.success(), "C driver failed");
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");

    let mut indices = Vec::with_capacity(samples.len());
    let mut state_line = String::new();
    for line in stdout.lines() {
        if line.starts_with("STATE ") {
            state_line = line.to_string();
        } else {
            indices.push(line.parse::<i32>().expect("parse index"));
        }
    }
    assert_eq!(indices.len(), samples.len());
    (indices, state_line)
}

/// Generates a rich synthetic SGP4x raw signal exercising blackout, learning,
/// baseline drift, VOC/NOx spikes, prolonged gating, recovery, and clamping.
fn build_voc_signal(len: usize) -> Vec<u16> {
    let mut samples = Vec::with_capacity(len);
    for i in 0..len {
        let sraw = match i {
            // Invalid / edge-case inputs during and right after blackout
            10 => 0,
            50 => 65_000,
            51 => 65_535,
            52 => 15_000, // below VOC_SRAW_MINIMUM (20000) -> clamped to 20001
            53 => 60_000, // above VOC_SRAW_MINIMUM + 32767 -> clamped to 52767
            // Baseline clean air with small ripple
            0..=2_999 => 31_000 + ((i % 17) as u16) * 5,
            // Strong VOC event (SRAW drops when VOC rises) triggering gating
            3_000..=14_500 => 25_000 - ((i % 11) as u16) * 10,
            // Recovery back to baseline with gradual drift
            _ => 31_500 + ((i % 23) as u16) * 4,
        };
        samples.push(sraw);
    }
    samples
}

fn build_nox_signal(len: usize) -> Vec<u16> {
    let mut samples = Vec::with_capacity(len);
    for i in 0..len {
        let sraw = match i {
            20 => 0,
            60 => 65_000,
            61 => 8_000,  // below NOX_SRAW_MINIMUM (10000) -> clamped to 10001
            62 => 55_000, // above NOX_SRAW_MINIMUM + 32767 -> clamped to 42767
            // Baseline
            0..=3_999 => 16_000 + ((i % 13) as u16) * 6,
            // Strong NOx event (SRAW rises when NOx rises)
            4_000..=12_000 => 22_000 + ((i % 19) as u16) * 12,
            // Recovery
            _ => 16_200 + ((i % 7) as u16) * 5,
        };
        samples.push(sraw);
    }
    samples
}

#[test]
#[ignore = "requires upstream Sensirion C reference sources in SENSIRION_C_REF_DIR or parent directory"]
fn fix16_voc_matches_c_fixpoint() {
    let samples = build_voc_signal(16_000);
    let tuning = VocTuning::default();
    let header = format!(
        "0 {} {} {} {} {} {} 0 0 0",
        tuning.index_offset,
        tuning.learning_time_offset_hours,
        tuning.learning_time_gain_hours,
        tuning.gating_max_duration_minutes,
        tuning.std_initial,
        tuning.gain_factor
    );
    let (c_indices, c_state) = run_driver(c_fixpoint_bin(), &header, &samples);

    let mut algo = FixedVocAlgorithm::new();
    for (i, (&sraw, &expected)) in samples.iter().zip(&c_indices).enumerate() {
        let got = algo.process(sraw).map(i32::from).unwrap_or(0);
        // Upstream C overflows signed int32_t in `F16(1.) + fix16_exp(x)` when
        // `10.3972 <= x <= 50.0`, producing a tiny negative sigmoid value that
        // can shift the rounded VOC index by 1.
        assert!(
            (got - expected).abs() <= 1,
            "VOC fix16 mismatch at sample {i} (sraw={sraw}): got={got}, expected={expected}"
        );
    }

    let (st0, st1) = algo.state().to_raw();
    let parts: Vec<&str> = c_state.split_whitespace().collect();
    let c_st0 = parts[1].parse::<i32>().unwrap();
    let c_st1 = parts[2].parse::<i32>().unwrap();
    let max_state_drift = Fix16::from_i16(30).to_raw();
    assert!(
        (st0.to_raw() - c_st0).abs() <= max_state_drift,
        "VOC fix16 state0 drift: rust={}, c={c_st0}",
        st0.to_raw()
    );
    assert!(
        (st1.to_raw() - c_st1).abs() <= max_state_drift,
        "VOC fix16 state1 drift: rust={}, c={c_st1}",
        st1.to_raw()
    );
}

#[test]
#[ignore = "requires upstream Sensirion C reference sources in SENSIRION_C_REF_DIR or parent directory"]
fn fix16_nox_bit_exact_against_c_fixpoint() {
    let samples = build_nox_signal(16_000);
    let tuning = NoxTuning::default();
    let header = format!(
        "1 {} {} 12 {} 50 {} 0 0 0",
        tuning.index_offset,
        tuning.learning_time_offset_hours,
        tuning.gating_max_duration_minutes,
        tuning.gain_factor
    );
    let (c_indices, _) = run_driver(c_fixpoint_bin(), &header, &samples);

    let mut algo = FixedNoxAlgorithm::new();
    for (i, (&sraw, &expected)) in samples.iter().zip(&c_indices).enumerate() {
        let got = algo.process(sraw).map(i32::from).unwrap_or(0);
        assert_eq!(
            got, expected,
            "NOx fix16 mismatch at sample {i} (sraw={sraw})"
        );
    }
}

#[test]
#[ignore = "requires upstream Sensirion C reference sources in SENSIRION_C_REF_DIR or parent directory"]
fn fix16_custom_tuning_and_state_persistence_bit_exact_against_c_fixpoint() {
    let tuning = VocTuning {
        index_offset: 120,
        learning_time_offset_hours: 24,
        learning_time_gain_hours: 18,
        gating_max_duration_minutes: 0, // gating disabled
        std_initial: 80,
        gain_factor: 300,
    };

    // Warm up for 4 hours (> 3h persistence threshold) to get a realistic state.
    let warmup = build_voc_signal(14_400);
    let mut algo1 = FixedVocAlgorithm::try_with_config(Duration::from_secs(1), tuning).unwrap();
    for &s in &warmup {
        let _ = algo1.process(s);
    }

    let saved = algo1.state();
    let restored = VocState::<Fix16>::from_le_bytes(saved.to_le_bytes());
    let (st0, st1) = restored.to_raw();

    let follow_up = build_voc_signal(2_000);
    let header = format!(
        "0 {} {} {} {} {} {} 1 {} {}",
        tuning.index_offset,
        tuning.learning_time_offset_hours,
        tuning.learning_time_gain_hours,
        tuning.gating_max_duration_minutes,
        tuning.std_initial,
        tuning.gain_factor,
        st0.to_raw(),
        st1.to_raw()
    );
    let (c_indices, _) = run_driver(c_fixpoint_bin(), &header, &follow_up);

    let mut algo2 = FixedVocAlgorithm::try_with_config(Duration::from_secs(1), tuning).unwrap();
    algo2.set_state(restored);

    for (i, (&sraw, &expected)) in follow_up.iter().zip(&c_indices).enumerate() {
        let got = algo2.process(sraw).map(i32::from).unwrap_or(0);
        assert_eq!(
            got, expected,
            "VOC fix16 custom+restored mismatch at sample {i}"
        );
    }
}

#[cfg(any(feature = "std", feature = "libm"))]
#[test]
#[ignore = "requires upstream Sensirion C reference sources in SENSIRION_C_REF_DIR or parent directory"]
fn float_voc_matches_c_float_1s_and_10s() {
    for interval_secs in [1u64, 10u64] {
        let samples = build_voc_signal(if interval_secs == 1 { 16_000 } else { 2_500 });
        let tuning = VocTuning::default();
        let header = format!(
            "0 {interval_secs}.0 {} {} {} {} {} {} 0 0 0",
            tuning.index_offset,
            tuning.learning_time_offset_hours,
            tuning.learning_time_gain_hours,
            tuning.gating_max_duration_minutes,
            tuning.std_initial,
            tuning.gain_factor
        );
        let (c_indices, c_state) = run_driver(c_float_bin(), &header, &samples);

        let mut algo =
            FloatVocAlgorithm::try_with_config(Duration::from_secs(interval_secs), tuning).unwrap();
        for (i, (&sraw, &expected)) in samples.iter().zip(&c_indices).enumerate() {
            let got = algo.process(sraw).map(i32::from).unwrap_or(0);
            if cfg!(feature = "std") {
                assert_eq!(
                    got, expected,
                    "VOC f32 ({interval_secs}s) mismatch at sample {i} (sraw={sraw})"
                );
            } else {
                // Pure-Rust libm::expf can differ from glibc expf by up to 1 ULP,
                // occasionally crossing a .5 integer rounding boundary.
                assert!(
                    (got - expected).abs() <= 1,
                    "VOC f32/libm ({interval_secs}s) mismatch at sample {i} (sraw={sraw}): got={got}, expected={expected}"
                );
            }
        }

        let (st0, st1) = algo.state().to_raw();
        let parts: Vec<&str> = c_state.split_whitespace().collect();
        let c_st0: f32 = parts[1].parse().unwrap();
        let c_st1: f32 = parts[2].parse().unwrap();
        let tol0 = 1e-5 * c_st0.abs().max(1.0);
        let tol1 = 1e-5 * c_st1.abs().max(1.0);
        assert!(
            (st0 - c_st0).abs() <= tol0,
            "VOC f32 state0 drift: rust={st0}, c={c_st0}"
        );
        assert!(
            (st1 - c_st1).abs() <= tol1,
            "VOC f32 state1 drift: rust={st1}, c={c_st1}"
        );
    }
}

#[cfg(any(feature = "std", feature = "libm"))]
#[test]
#[ignore = "requires upstream Sensirion C reference sources in SENSIRION_C_REF_DIR or parent directory"]
fn float_nox_matches_c_float_1s_and_10s() {
    for interval_secs in [1u64, 10u64] {
        let samples = build_nox_signal(if interval_secs == 1 { 16_000 } else { 2_500 });
        let tuning = NoxTuning::default();
        let header = format!(
            "1 {interval_secs}.0 {} {} 12 {} 50 {} 0 0 0",
            tuning.index_offset,
            tuning.learning_time_offset_hours,
            tuning.gating_max_duration_minutes,
            tuning.gain_factor
        );
        let (c_indices, _) = run_driver(c_float_bin(), &header, &samples);

        let mut algo =
            FloatNoxAlgorithm::try_with_config(Duration::from_secs(interval_secs), tuning).unwrap();
        for (i, (&sraw, &expected)) in samples.iter().zip(&c_indices).enumerate() {
            let got = algo.process(sraw).map(i32::from).unwrap_or(0);
            if cfg!(feature = "std") {
                assert_eq!(
                    got, expected,
                    "NOx f32 ({interval_secs}s) mismatch at sample {i} (sraw={sraw})"
                );
            } else {
                assert!(
                    (got - expected).abs() <= 1,
                    "NOx f32/libm ({interval_secs}s) mismatch at sample {i} (sraw={sraw}): got={got}, expected={expected}"
                );
            }
        }
    }
}

#[cfg(any(feature = "std", feature = "libm"))]
#[test]
#[ignore = "requires upstream Sensirion C reference sources in SENSIRION_C_REF_DIR or parent directory"]
fn float_custom_tuning_and_state_persistence_matches_c_float() {
    let tuning = VocTuning {
        index_offset: 80,
        learning_time_offset_hours: 6,
        learning_time_gain_hours: 24,
        gating_max_duration_minutes: 60,
        std_initial: 100,
        gain_factor: 180,
    };

    let mut algo1 = FloatVocAlgorithm::try_with_config(Duration::from_secs(1), tuning).unwrap();
    for &s in &build_voc_signal(14_400) {
        let _ = algo1.process(s);
    }
    let saved = algo1.state();
    let restored = VocState::<f32>::from_le_bytes(saved.to_le_bytes());
    let (st0, st1) = restored.to_raw();

    let follow_up = build_voc_signal(2_000);
    let header = format!(
        "0 1.0 {} {} {} {} {} {} 1 {:.9} {:.9}",
        tuning.index_offset,
        tuning.learning_time_offset_hours,
        tuning.learning_time_gain_hours,
        tuning.gating_max_duration_minutes,
        tuning.std_initial,
        tuning.gain_factor,
        st0,
        st1
    );
    let (c_indices, _) = run_driver(c_float_bin(), &header, &follow_up);

    let mut algo2 = FloatVocAlgorithm::try_with_config(Duration::from_secs(1), tuning).unwrap();
    algo2.set_state(restored);

    for (i, (&sraw, &expected)) in follow_up.iter().zip(&c_indices).enumerate() {
        let got = algo2.process(sraw).map(i32::from).unwrap_or(0);
        assert_eq!(
            got, expected,
            "VOC f32 custom+restored mismatch at sample {i}"
        );
    }
}
