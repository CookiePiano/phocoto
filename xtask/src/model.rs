//! Prepares the `BiRefNet` lite weights that ship with the application.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::{Context, Result, ensure};
use half::f16;
use safetensors::tensor::{Dtype, SafeTensors, View};
use sha2::{Digest, Sha256};

const REVISION: &str = "2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc";
const SOURCE_SHA256: &str = "4417d89795250e698c3cb0ae8df15743810065f646f48a694fdfa7ca052d0815";
const MAX_DOWNLOAD_BYTES: u64 = 256 * 1024 * 1024;

/// Tensors that only exist for training or that the port computes itself.
const UNUSED_SUFFIXES: [&str; 2] = ["num_batches_tracked", "relative_position_index"];
const UNUSED_PREFIXES: [&str; 2] = ["decoder.conv_ms_spvn_", "decoder.gdt_convs_pred_"];

struct HalfTensor {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl View for HalfTensor {
    fn dtype(&self) -> Dtype {
        Dtype::F16
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.bytes)
    }

    fn data_len(&self) -> usize {
        self.bytes.len()
    }
}

pub(crate) fn output_path() -> PathBuf {
    crate::workspace_root().join("assets/models/birefnet-lite-fp16.safetensors")
}

pub(crate) fn prepare() -> Result<()> {
    let output = output_path();
    if output.exists() {
        let is_valid = std::fs::read(&output)
            .ok()
            .and_then(|bytes| SafeTensors::read_metadata(&bytes).ok())
            .and_then(|(_, metadata)| {
                metadata
                    .metadata()
                    .as_ref()
                    .and_then(|entries| entries.get("revision"))
                    .map(|revision| revision == REVISION)
            })
            .unwrap_or(false);
        if is_valid {
            println!("Model already prepared: {}", output.display());
            return Ok(());
        }
        println!(
            "Existing model is incomplete or outdated; rebuilding {}",
            output.display()
        );
    }

    let source = match std::env::var_os("PHOCOTO_MODEL_SOURCE") {
        Some(path) => {
            std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?
        }
        None => download()?,
    };
    let digest = hex(&Sha256::digest(&source));
    ensure!(
        digest == SOURCE_SHA256,
        "model checksum mismatch: expected {SOURCE_SHA256}, got {digest}"
    );

    let converted = convert(&source)?;
    let parent = output.parent().context("model path has no parent")?;
    std::fs::create_dir_all(parent)?;
    let temporary = output.with_extension("tmp");
    std::fs::write(&temporary, &converted)?;
    std::fs::rename(&temporary, &output)?;
    println!(
        "Model ready: {} ({} MB)",
        output.display(),
        converted.len() / 1_000_000
    );
    Ok(())
}

fn download() -> Result<Vec<u8>> {
    let url = format!(
        "https://huggingface.co/ZhengPeng7/BiRefNet_lite/resolve/{REVISION}/model.safetensors"
    );
    println!("Downloading {url}");
    ureq::get(&url)
        .call()
        .context("requesting the model")?
        .body_mut()
        .with_config()
        .limit(MAX_DOWNLOAD_BYTES)
        .read_to_vec()
        .context("downloading the model")
}

fn convert(source: &[u8]) -> Result<Vec<u8>> {
    let tensors = SafeTensors::deserialize(source).context("parsing the model")?;
    let mut converted: Vec<(String, HalfTensor)> = Vec::new();
    for (name, view) in tensors.iter() {
        if is_unused(name) {
            continue;
        }
        ensure!(view.dtype() == Dtype::F32, "tensor `{name}` is not f32");
        let bytes = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|raw| f16::from_f32(f32::from_le_bytes(*raw)).to_le_bytes())
            .collect();
        converted.push((
            name.to_owned(),
            HalfTensor {
                shape: view.shape().to_vec(),
                bytes,
            },
        ));
    }
    converted.sort_by(|(a, _), (b, _)| a.cmp(b));
    let metadata = HashMap::from([
        ("source".to_owned(), "ZhengPeng7/BiRefNet_lite".to_owned()),
        ("revision".to_owned(), REVISION.to_owned()),
        ("license".to_owned(), "MIT".to_owned()),
    ]);
    safetensors::serialize(converted, Some(metadata)).context("writing the converted model")
}

fn is_unused(name: &str) -> bool {
    UNUSED_SUFFIXES.iter().any(|suffix| name.ends_with(suffix))
        || UNUSED_PREFIXES
            .iter()
            .any(|prefix| name.starts_with(prefix))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn single_tensor(name: &str, values: &[f32]) -> Vec<u8> {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let view = safetensors::tensor::TensorView::new(Dtype::F32, vec![values.len()], &bytes)
            .expect("valid view");
        safetensors::serialize([(name, view)], None).expect("serializable")
    }

    #[test]
    fn convert_should_store_weights_as_half_precision() {
        let converted = convert(&single_tensor("bb.weight", &[1.5, -2.0])).expect("converts");
        let tensors = SafeTensors::deserialize(&converted).expect("valid file");
        let tensor = tensors.tensor("bb.weight").expect("tensor kept");
        let expected: Vec<u8> = [1.5_f32, -2.0]
            .iter()
            .flat_map(|value| f16::from_f32(*value).to_le_bytes())
            .collect();
        assert_eq!(
            (tensor.dtype(), tensor.data()),
            (Dtype::F16, expected.as_slice()),
            "values must survive as little endian f16"
        );
    }

    #[test]
    fn convert_should_drop_training_only_tensors() {
        let converted =
            convert(&single_tensor("decoder.conv_ms_spvn_4.weight", &[1.0])).expect("converts");
        let tensors = SafeTensors::deserialize(&converted).expect("valid file");
        assert!(tensors.is_empty(), "supervision heads are not shipped");
    }

    #[test]
    fn convert_should_be_deterministic_regardless_of_input_order() {
        let a_bytes: Vec<u8> = [1.0_f32, 2.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [-3.0_f32, 4.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let a = safetensors::tensor::TensorView::new(Dtype::F32, vec![2], &a_bytes)
            .expect("valid view");
        let b = safetensors::tensor::TensorView::new(Dtype::F32, vec![2], &b_bytes)
            .expect("valid view");
        let ab = safetensors::serialize([("a.weight", a.clone()), ("b.weight", b.clone())], None)
            .expect("serializable");
        let ba =
            safetensors::serialize([("b.weight", b), ("a.weight", a)], None).expect("serializable");
        let converted_ab = convert(&ab).expect("converts ab");
        let converted_ba = convert(&ba).expect("converts ba");
        let (header_ab, meta_ab) = SafeTensors::read_metadata(&converted_ab).expect("valid ab");
        let (header_ba, meta_ba) = SafeTensors::read_metadata(&converted_ba).expect("valid ba");
        assert_eq!(
            (
                meta_ab.offset_keys(),
                meta_ab.metadata(),
                &converted_ab[8 + header_ab..],
            ),
            (
                meta_ba.offset_keys(),
                meta_ba.metadata(),
                &converted_ba[8 + header_ba..],
            ),
            "tensor order, metadata, and binary payload are deterministic regardless of input order"
        );
    }
}
