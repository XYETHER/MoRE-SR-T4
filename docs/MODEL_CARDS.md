# MoRE-SR T4 model cards

Design goal: maximum speed with reasonable quality on a Tesla T4 Colab GPU.

MoRE-SR stands for Mixture of Routed Experts.

## Input

The model can take in images and videos through the Colab notebook.

## Release artifacts

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `MoRE-SR-2-Experts.xyether` | 82,873,856 | `2fa7871db1570c448c1be5d0d529e4f531347071c14f5a73fbded72846d23cc5` |
| `MoRE-SR-2-Experts.safetensors` | 76,377,710 | `8cba49fae25de40760ecab3e1b068a696dab2524c5e3ce3f4893bd0f67119db2` |

The `.xyether` file is a GitHub Release asset. The safetensors file contains the weights without the T4 runtime.

## Anime expert

The Anime expert provides 2x animation upscaling. Select it with the router or force `anime`.

- Package group: `anime.*`, 86 float16 tensors.
- Parameters: 7,099,359 (7.10M).
- Source SHA-256: `882acbf25ce4d36d3f112b56b2c56dd6f23faafdf67b9246d887daa5d0044712`.

## IRL General expert

The IRL General expert provides 2x live-action upscaling. Select it with the router or force `general`.

- Package group: `general.*`, 86 float16 tensors.
- Parameters: 7,037,071 (7.04M).
- Source SHA-256: `fc9497f1cf8b9d3104fb625fd1f6b16e473683c79b91454324864eca14aa15d3`.

## Router

The router chooses Anime or IRL General once per shot. Force `anime` or `general` to select a route manually.

- Package group: `router.*`, 326 tensors, including 53 int64 counters.

<img src="https://cdn.simpleicons.org/mistralai/FA520F" alt="Mistral AI" width="16" height="16" /> made with NemoCHONK nano
