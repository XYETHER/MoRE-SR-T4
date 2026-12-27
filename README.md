# MoRE-SR T4 ✨

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/XYETHER/MoRE-SR-T4/blob/main/notebooks/MoRE-SR-2-Experts-T4.ipynb)
![Tesla T4](https://img.shields.io/badge/Tesla-T4-76B900)
![2x Upscaling](https://img.shields.io/badge/upscaling-2x-7c3aed)
![safetensors](https://img.shields.io/badge/weights-safetensors-2563eb)
![Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)

MoRE-SR is a focused 2x upscaler for animation and live action. Two specialized experts share one package, and a router chooses the right one for each shot.

MoRE-SR stands for Mixture of Routed Experts: the router selects the Anime or IRL General expert for each shot.

Goal: maximum speed with reasonable quality on a Tesla T4 Colab GPU.

```text
shot → router → Anime / IRL General
```

## Models and techniques

- Anime expert: preserves clean lines and animation detail.
- IRL General expert: handles live-action footage, including faces and fine texture.
- Per-shot router: selects a specialist once per shot; `anime` or `general` can be forced manually.
- T4 packaging: weights, CUDA kernels, and the export runtime are bundled in each `.xyether` package.

## Preview

![Anime and IRL face results](previews/more-sr-results.png)

## Run

[Open the Colab notebook](https://colab.research.google.com/github/XYETHER/MoRE-SR-T4/blob/main/notebooks/MoRE-SR-2-Experts-T4.ipynb)

1. Choose **Tesla T4** under Runtime > Change runtime type.
2. Run the cell. It downloads the package from the GitHub release and checks its size and SHA-256.
3. Upload an image or video, choose a route and codec, and run.

## Files

- [MoRE-SR-2-Experts.xyether](https://github.com/XYETHER/MoRE-SR-T4/releases/download/v0.1.0/MoRE-SR-2-Experts.xyether): complete T4 package.
- [MoRE-SR-2-Experts.safetensors](https://github.com/XYETHER/MoRE-SR-T4/releases/download/v0.1.0/MoRE-SR-2-Experts.safetensors): weights without the runtime.
- [Colab notebook](notebooks/MoRE-SR-2-Experts-T4.ipynb).

## Details

[Model cards](docs/MODEL_CARDS.md) cover the models and artifacts.

Code and docs: Apache-2.0.
