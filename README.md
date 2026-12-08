# sgp4x-gas-index-algorithm

Pure Rust `no_std` / `no_alloc` implementation of Sensirion's VOC and NOx Gas
Index Algorithm (v3.2.2) for SGP40 and SGP41 metal-oxide gas sensors.

## Features

- **`no_std` and `no_alloc`:** Zero heap allocations and `#![forbid(unsafe_code)]`.
- **Two numeric backends:**
  - `Fix16` (`FixedVocAlgorithm`, `FixedNoxAlgorithm`): Always available with zero
    dependencies. Uses 32-bit integer Q16.16 fixed-point arithmetic with no
    floating-point or hardware-divide instructions, targeting Cortex-M0 and other
    FPU-less microcontrollers.
  - `f32` (`FloatVocAlgorithm`, `FloatNoxAlgorithm`): Enabled via `std`
    (default) or `libm` (`no_std`), using native floating-point arithmetic.
- **Custom sampling intervals and tuning:** Configure sampling intervals up to
  1 hour and Sensirion's documented tuning parameters with validated bounds.
- **VOC state persistence:** Save and restore `VocState` across short power
  interruptions using raw values, 8-byte little-endian encoding, or `serde`.

## Cargo Features

| Feature | Default | Description |
|---------|---------|-------------|
| `std`   | Yes     | Enables the `f32` backend using `std` math. |
| `libm`  | No      | Enables the `f32` backend in `no_std` builds using pure-Rust `libm`. |
| `serde` | No      | Derives `Serialize` and `Deserialize` on `VocState`, `VocTuning`, `NoxTuning`, and `Fix16`. |
| `defmt` | No      | Derives `defmt::Format` on public configuration, state, and error types. |

For `no_std` fixed-point builds with zero dependencies:

```toml
[dependencies]
sgp4x-gas-index-algorithm = { version = "0.1", default-features = false }
```

## Quick Start

```rust
use sgp4x_gas_index_algorithm::FixedVocAlgorithm;

let mut voc = FixedVocAlgorithm::new();

// First 46 samples at 1 s interval fall within the 45 s sensor blackout.
for _ in 0..46 {
    assert_eq!(voc.process(30_000), None);
}

// Subsequent samples yield a VOC index in 1..=500.
let index = voc.process(30_000).expect("past blackout");
assert!((1..=500).contains(&index));
```

## License

This crate is an independent Rust port derived from Sensirion's upstream
[`gas-index-algorithm`](https://github.com/Sensirion/gas-index-algorithm) C
reference implementation and is not affiliated with or endorsed by Sensirion AG.

Licensed under the BSD-3-Clause License. See [LICENSE](LICENSE) for details.
