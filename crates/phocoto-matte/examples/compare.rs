//! Compares the port with a reference mask.
//!
//! Usage: `compare <model> <gpu|cpu> <raw rgb> <raw f32 mask> [repeat]`

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use phocoto_matte::{Matte, Processor};

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [model, processor, rgb, mask, rest @ ..] = arguments.as_slice() else {
        anyhow::bail!("usage: compare <model> <gpu|cpu> <rgb> <mask> [repeat]");
    };
    let processor = match processor.as_str() {
        "gpu" => Processor::Gpu,
        "cpu" => Processor::Cpu,
        other => anyhow::bail!("expected `gpu` or `cpu`, got `{other}`"),
    };
    let repeat = rest.first().map_or(Ok(1), |count| count.parse())?;
    let rgb = std::fs::read(rgb).context("reading the image")?;
    let expected_bytes = std::fs::read(mask).context("reading the reference mask")?;
    anyhow::ensure!(
        expected_bytes.len() == phocoto_matte::MASK_BYTES * 4,
        "expected {} bytes of f32 mask data, got {}",
        phocoto_matte::MASK_BYTES * 4,
        expected_bytes.len()
    );
    let expected: Vec<f64> = expected_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|raw| f64::from(f32::from_le_bytes(*raw)))
        .collect();

    let start = Instant::now();
    let matte = Matte::load(Path::new(model), processor)?;
    println!("load {:?}", start.elapsed());
    for _ in 0..repeat {
        let start = Instant::now();
        let mask = matte.predict(&rgb)?;
        let elapsed = start.elapsed();
        let total: f64 = mask
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (f64::from(*actual) / 255.0 - expected).abs())
            .sum();
        let count = u32::try_from(mask.len()).context("mask too large")?;
        let worst = mask
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (f64::from(*actual) / 255.0 - expected).abs())
            .fold(0.0, f64::max);
        println!(
            "predict {elapsed:?} mae {:.6} max {worst:.4}",
            total / f64::from(count)
        );
    }
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines().filter(|line| line.starts_with("VmHWM")) {
            println!("{line}");
        }
    }
    Ok(())
}
