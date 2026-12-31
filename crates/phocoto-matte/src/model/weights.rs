//! Converts the shipped weights while they are loaded.

use burn::store::burn_pack::Tensor as PackTensor;
use burn::store::{
    FloatCastAdapter, ModuleAdapter, ModuleContext, PyTorchToBurnAdapter, bridge::map_data,
};
use burn::tensor::{DType, Shape, TensorData, f16};
use rayon::prelude::*;

const LINEAR: &str = "Struct:Linear";
/// Rows that are transposed together, so that every cache line is read only once.
const BLOCK: usize = 16;

/// Does the same as [`PyTorchToBurnAdapter`] followed by a cast to `f32`, but converts
/// half precision weights on all cores.
#[derive(Debug, Clone)]
pub(crate) struct WeightAdapter;

impl ModuleAdapter for WeightAdapter {
    fn adapt(&self, tensor: PackTensor, context: ModuleContext<'_>) -> PackTensor {
        if tensor.dtype != DType::F16 {
            let adapter = PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32));
            return adapter.adapt(tensor, context);
        }
        if context.module_type() == Some(LINEAR) && tensor.shape.len() == 2 {
            let shape = Shape::from([tensor.shape[1], tensor.shape[0]]);
            let name = tensor.name.clone();
            return map_data(tensor, name, DType::F32, shape, |data| {
                let [rows, columns] = [data.shape()[0], data.shape()[1]];
                TensorData::new(widen_transposed(&data, columns), [columns, rows])
            });
        }
        let tensor = PyTorchToBurnAdapter.adapt(tensor, context);
        let (name, shape) = (tensor.name.clone(), tensor.shape.clone());
        map_data(tensor, name, DType::F32, shape, |data| {
            TensorData::new(widen(&data), data.shape().clone())
        })
    }

    fn get_alternative_param_name(&self, name: &str, container: &str) -> Option<String> {
        PyTorchToBurnAdapter.get_alternative_param_name(name, container)
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}

fn widen(data: &TensorData) -> Vec<f32> {
    data.as_bytes()
        .as_chunks::<2>()
        .0
        .par_iter()
        .with_min_len(4096)
        .map(|raw| f16::from_le_bytes(*raw).to_f32())
        .collect()
}

fn widen_transposed(data: &TensorData, columns: usize) -> Vec<f32> {
    transpose_with(data.as_bytes().as_chunks::<2>().0, columns, |raw| {
        f16::from_le_bytes(*raw).to_f32()
    })
}

/// Swaps the rows and columns of a matrix with `columns` values per row.
fn transpose_with<T: Sync>(
    values: &[T],
    columns: usize,
    convert: impl Fn(&T) -> f32 + Sync,
) -> Vec<f32> {
    if columns == 0 || values.len() < columns {
        return Vec::new();
    }
    let rows = values.len() / columns;
    let mut out = vec![0.0; rows * columns];
    out.par_chunks_mut(BLOCK * rows)
        .enumerate()
        .for_each(|(block, out)| {
            for (row, line) in values.chunks_exact(columns).enumerate() {
                let line = &line[block * BLOCK..];
                for (out, value) in out.chunks_exact_mut(rows).zip(line) {
                    out[row] = convert(value);
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::module::{Module, Param};
    use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
    use burn::store::{ModuleSnapshot, SafetensorsStore};
    use burn::tensor::{Device, Distribution, Tensor, Tolerance};

    #[derive(Module, Debug)]
    struct Layers {
        linear: Linear,
        norm: LayerNorm,
    }

    impl Layers {
        fn new() -> Self {
            let device = Device::flex();
            Self {
                linear: LinearConfig::new(37, 19).init(&device),
                norm: LayerNormConfig::new(19).init(&device),
            }
        }

        fn load(bytes: Vec<u8>, adapter: impl ModuleAdapter + 'static) -> [TensorData; 3] {
            let mut layers = Self::new();
            let mut store = SafetensorsStore::from_bytes(Some(bytes)).with_from_adapter(adapter);
            layers.load_from(&mut store).expect("all weights are there");
            let bias = layers.linear.bias.expect("has a bias");
            [
                layers.linear.weight.val().into_data(),
                bias.val().into_data(),
                layers.norm.gamma.val().into_data(),
            ]
        }
    }

    #[test]
    fn weight_adapter_should_match_the_adapters_of_burn() {
        use burn::store::BurnToPyTorchAdapter;

        let mut layers = Layers::new();
        layers.norm.gamma = Param::from_tensor(Tensor::random(
            [19],
            Distribution::Uniform(0.5, 2.0),
            &Device::flex(),
        ));
        let half = BurnToPyTorchAdapter.chain(FloatCastAdapter::to(DType::F16));
        let mut store = SafetensorsStore::from_bytes(None).with_to_adapter(half);
        layers.save_into(&mut store).expect("writable");
        let bytes = store.get_bytes().expect("just written");

        let expected = PyTorchToBurnAdapter.chain(FloatCastAdapter::to(DType::F32));
        let pairs = Layers::load(bytes.clone(), WeightAdapter)
            .into_iter()
            .zip(Layers::load(bytes, expected));
        for (actual, expected) in pairs {
            actual.assert_approx_eq::<f32>(&expected, Tolerance::absolute(0.0));
        }
    }

    #[test]
    fn transpose_with_should_handle_zero_or_short_inputs() {
        assert!(
            transpose_with::<u8>(&[], 0, |_| 1.0).is_empty()
                && transpose_with(&[1_u8, 2], 4, |value| f32::from(*value)).is_empty(),
            "empty or undersized matrices return empty without panicking"
        );
    }
}
