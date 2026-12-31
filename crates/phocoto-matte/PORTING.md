# Porting notes: BiRefNet lite

Source: `birefnet.py` from [ZhengPeng7/BiRefNet_lite](https://huggingface.co/ZhengPeng7/BiRefNet_lite)
at revision `2ae66b9b0d60c56f52edeb37328a1fa5e425bfcc` (MIT). The embedded Swin
Transformer comes from Microsoft (MIT).

## API mapping

| Reference | Port |
|---|---|
| `SwinTransformer` (`swin_v1_t`), `BasicLayer`, `SwinTransformerBlock` | `model/swin.rs`: `SwinTransformer`, `Stage`, `Block` |
| `WindowAttention`, `PatchMerging`, `PatchEmbed`, `Mlp` | same names in `model/swin.rs` |
| `DeformableConv2d`, `ASPPDeformable`, `BasicDecBlk` | `model/decoder.rs`: `DeformableConv`, `DeformableAspp`, `DecoderBlock` |
| `SimpleConvs`, `BasicLatBlk`, `gdt_convs_*` | `ImageBlock`, `LateralBlock`, `GradientGate` |
| `Decoder`, `BiRefNet` | `Decoder`, `BiRefNet` |
| `torchvision.ops.deform_conv2d` | Burn operator on the GPU, `model/host/deform.rs` on the CPU |

## Deliberate differences

- Inference only: supervision heads, gradient labels, dropout and stochastic depth are gone.
- Only the configuration used by the lite weights exists (`cat` multi-scale input,
  deformable ASPP, input patches in the decoder). Other backbones and refiners are not ported.
- Tokens stay channels-last between Swin blocks instead of being flattened.
- `relative_position_index` and the shifted window mask are computed, not loaded.
- Weights ship as f16 and are widened to f32 when loaded.
- The input is always 1024x1024 RGB; the caller scales the photo and the mask.

## CPU kernels

The GPU runs the Burn operations of `model/swin.rs` and `model/decoder.rs`. For tensors in
main memory the same modules call the kernels in `model/host`, which compute whole blocks in
small tiles on all cores. They are mathematically equal to the Burn operations and differ
only in rounding:

- Batch normalization is merged into the convolution before it.
- `gelu`, `sigmoid` and `softmax` use polynomials with an error below 1e-6.
- The last block reduces the feature to one channel before scaling it to the full
  resolution, and merges its three convolutions of the image into one (`model/host/exit.rs`).

The unit tests compare every kernel with the Burn operations it replaces.

## Verification

`examples/compare.rs` compares the mask with the official PyTorch model (f32) for the same
input. Mean absolute error is below 0.0001 on the CPU and on the GPU (Vulkan).
