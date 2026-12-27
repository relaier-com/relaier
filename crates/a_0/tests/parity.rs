//! The logits match the Python model's (fixtures: `make_fixtures.py`).

use std::path::{Path, PathBuf};

use a_0::{A0, Device, FromDeviceStr};
use base::{AnomalyDetector, Error, HfRef, Series, Weights};

/// Largest accepted difference to the Python logits.
const TOLERANCE: f32 = 1e-4;

/// The CPU, the Apple GPU with `--features metal`, and the NVIDIA GPU with `--features cuda`.
fn devices() -> Vec<Device> {
    let mut devices = vec![Device::Cpu];
    if cfg!(feature = "metal") {
        devices.push(Device::from_device_str("metal").unwrap());
    }
    if cfg!(feature = "cuda") {
        devices.push(Device::from_device_str("cuda").unwrap());
    }
    devices
}

fn check(model: &Path, cases: &Path) {
    for device in devices() {
        check_on(&device, model, cases);
    }
}

fn check_on(device: &Device, model: &Path, cases: &Path) {
    let model = A0::load(&Weights::Path(model.into()), device).unwrap();
    let tensors = candle_core::safetensors::load(cases, &Device::Cpu).unwrap();
    let mut checked = 0;
    for (key, series) in &tensors {
        let Some(name) = key.strip_suffix(".series") else {
            continue;
        };
        let expected = tensors[&format!("{name}.logits")].to_vec1::<f32>().unwrap();
        let series = Series::new(series.to_vec2().unwrap()).unwrap();
        let logits = model.detect(&series).unwrap().logits;
        assert_eq!(logits.len(), expected.len(), "{name}");
        let worst = logits
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, |worst: f32, d| {
                if d.is_nan() {
                    f32::INFINITY
                } else {
                    worst.max(d)
                }
            });
        println!(
            "{:?} {name}: largest difference {worst:.1e}",
            device.location()
        );
        assert!(
            worst < TOLERANCE,
            "{name} on {:?}: differs by {worst}",
            device.location()
        );
        checked += 1;
    }
    assert_eq!(checked, 7);
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

#[test]
fn tiny_model_matches_python() {
    check(
        &fixture("tiny.safetensors"),
        &fixture("tiny-cases.safetensors"),
    );
}

/// Needs the exported v1 and its cases in `runs/a0` (not in git).
#[test]
#[ignore = "needs runs/a0/a_0-v1.safetensors"]
fn v1_matches_python() {
    let runs = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/a0");
    check(
        &runs.join("a_0-v1.safetensors"),
        &runs.join("a_0-v1-cases.safetensors"),
    );
}

#[test]
fn refuses_missing_and_foreign_files() {
    for name in ["missing.safetensors", "tiny-cases.safetensors"] {
        assert!(matches!(
            A0::load(&Weights::Path(fixture(name)), &Device::Cpu),
            Err(Error::Weights(_))
        ));
    }
}

#[test]
fn refuses_a_repository_without_an_owner() {
    let hf = HfRef {
        repo: "no-owner".into(),
        file: "a_0-v1.safetensors".into(),
        revision: None,
    };
    assert!(matches!(
        A0::load(&Weights::Hf(hf), &Device::Cpu),
        Err(Error::Weights(_))
    ));
}

/// Downloads a small safetensors file that is not a.0's: run with `--ignored`, needs the network.
#[test]
#[ignore = "downloads from the Hugging Face Hub"]
fn downloads_from_the_hub_and_refuses_a_foreign_file() {
    let hf = HfRef {
        repo: "hf-internal-testing/tiny-random-bert".into(),
        file: "model.safetensors".into(),
        revision: None,
    };
    match A0::load(&Weights::Hf(hf), &Device::Cpu) {
        Err(Error::Weights(what)) => assert!(what.contains("no a.0 config"), "{what}"),
        other => panic!("{:?}", other.map(|m| m.name().to_owned())),
    }
}
