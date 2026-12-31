//! `BiRefNet` lite, ported from <https://github.com/ZhengPeng7/BiRefNet> (MIT).

mod decoder;
mod host;
mod swin;
mod weights;

use std::path::Path;
use std::sync::OnceLock;

use burn::module::Module;
use burn::store::{ModuleSnapshot, SafetensorsStore};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Tensor, TensorData};
use rayon::prelude::*;

use crate::{Error, INPUT_SIZE, MASK_BYTES, RGB_BYTES};
use decoder::{Decoder, DecoderBlock, join_scaled};
use swin::{Pyramid, SwinTransformer};
use weights::WeightAdapter;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// `PyTorch` parameter names that differ from the field names of this port.
const RENAMES: [(&str, &str); 6] = [
    (r"^squeeze_module\.0\.", "squeeze_module."),
    (r"global_avg_pool\.1\.", "global_conv."),
    (r"global_avg_pool\.2\.", "global_bn."),
    (r"gdt_convs_attn_(\d)\.0\.", "gate$1.attn."),
    (r"gdt_convs_(\d)\.0\.", "gate$1.conv."),
    (r"gdt_convs_(\d)\.1\.", "gate$1.bn."),
];

#[derive(Module, Debug)]
pub(crate) struct BiRefNet {
    bb: SwinTransformer,
    squeeze_module: DecoderBlock,
    decoder: Decoder,
}

impl BiRefNet {
    fn new(device: &Device) -> Self {
        let context: usize = decoder::CHANNELS.iter().sum();
        Self {
            bb: SwinTransformer::new(device),
            squeeze_module: DecoderBlock::new([context, decoder::CHANNELS[0]], device),
            decoder: Decoder::new(device),
        }
    }

    pub(crate) fn load(path: &Path, device: &Device) -> Result<Self, Error> {
        let mut model = Self::new(device);
        let mut store = SafetensorsStore::from_file(path)
            .with_from_adapter(WeightAdapter)
            .with_key_remapping(r"^decoder\.conv_out1\.0\.", "decoder.conv_out1.");
        for (pattern, replacement) in RENAMES {
            store = store.with_key_remapping(pattern, replacement);
        }
        let result = model
            .load_from(&mut store)
            .map_err(|error| Error::Weights(error.to_string()))?;
        if !result.is_success() || !result.unused.is_empty() {
            return Err(Error::Weights(result.to_string()));
        }
        Ok(model)
    }

    /// Predicts a foreground mask for a square RGB image of [`INPUT_SIZE`].
    pub(crate) fn predict(&self, rgb: &[u8], device: &Device) -> Result<Vec<u8>, Error> {
        if rgb.len() != RGB_BYTES {
            return Err(Error::InputSize(rgb.len()));
        }
        let logits = self.forward(&normalize(rgb, device));
        let mask = if host::holds(&logits) {
            host::sigmoid_to_bytes(logits)
        } else {
            (sigmoid(logits) * 255.0)
                .round()
                .clamp(0.0, 255.0)
                .into_data()
                .convert::<u8>()
                .try_into_vec::<u8>()
                .map_err(|error| Error::Inference(format!("{error:?}")))?
        };
        debug_assert_eq!(mask.len(), MASK_BYTES, "one mask value per input pixel");
        Ok(mask)
    }

    fn forward(&self, image: &Tensor<4>) -> Tensor<4> {
        let [x1, x2, x3, x4] = self.encode(image);
        let size = [x4.dims()[2], x4.dims()[3]];
        let context = join_scaled(vec![x1.clone(), x2.clone(), x3.clone(), x4], size);
        let x4 = self.squeeze_module.forward(context);
        self.decoder.forward(image, [x1, x2, x3, x4])
    }

    /// Runs the backbone at full and half scale and joins both pyramids.
    fn encode(&self, image: &Tensor<4>) -> Pyramid {
        let [_, _, height, width] = image.dims();
        let full = self.bb.forward(image.clone());
        let mut half = self
            .bb
            .forward(join_scaled(vec![image.clone()], [height / 2, width / 2]))
            .into_iter();
        full.map(|feature| {
            let coarse = half.next().expect("both pyramids have four levels");
            let size = [feature.dims()[2], feature.dims()[3]];
            join_scaled(vec![feature, coarse], size)
        })
    }
}

fn normalize_tables() -> &'static [[f32; 256]; 3] {
    static TABLES: OnceLock<[[f32; 256]; 3]> = OnceLock::new();
    TABLES.get_or_init(|| {
        std::array::from_fn(|channel| {
            std::array::from_fn(|value| {
                let byte = u8::try_from(value).unwrap_or(u8::MAX);
                (f32::from(byte) / 255.0 - MEAN[channel]) / STD[channel]
            })
        })
    })
}

fn normalize(rgb: &[u8], device: &Device) -> Tensor<4> {
    let tables = normalize_tables();
    let area = INPUT_SIZE * INPUT_SIZE;
    let mut planes = vec![0.0_f32; 3 * area];
    let (red, rest) = planes.split_at_mut(area);
    let (green, blue) = rest.split_at_mut(area);
    red.par_chunks_mut(INPUT_SIZE)
        .zip(green.par_chunks_mut(INPUT_SIZE))
        .zip(blue.par_chunks_mut(INPUT_SIZE))
        .zip(rgb.par_chunks_exact(INPUT_SIZE * 3))
        .for_each(|(((r_row, g_row), b_row), src_row)| {
            for (((r_out, g_out), b_out), &[r, g, b]) in r_row
                .iter_mut()
                .zip(g_row.iter_mut())
                .zip(b_row.iter_mut())
                .zip(src_row.as_chunks::<3>().0)
            {
                *r_out = tables[0][usize::from(r)];
                *g_out = tables[1][usize::from(g)];
                *b_out = tables[2][usize::from(b)];
            }
        });
    Tensor::from_data(
        TensorData::new(planes, [1, 3, INPUT_SIZE, INPUT_SIZE]),
        device,
    )
}
