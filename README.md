<h1 align="center">
ControlRef:<br>
Efficient Layout-Guided Multi-Instance Generation via Anchored 4D-RoPE
</h1>

<div align="center">
  <a href='https://arxiv.org/abs/2608.06878'><img src='https://img.shields.io/badge/arxiv-2608.06878-red'></a>
</div>

<p align="center">
Yunkai Yang,
<a href="https://yudongzhang.com/">Yudong Zhang</a>,
Xinying Chen,
Haoyuan Liang,
Yizhuo Niu,
Jinshuai Cheng,<br>
Kunquan Zhang,
Liziyue Fang,
Weitao Wan,
<a href="https://dongrunmin.github.io/">Runmin Dong</a><sup>*</sup>
</p>

<p align="center">
Sun Yat-sen University & Beijing Institute of Technology & Tsinghua University
</p>

<!-- <h3 align="center">🎉 Accepted by AAAI 2027</h3> -->


## Overview

<p align="center">
  <img src="assets/overview.png" height="90%">
</p>

**ControlRef** contains two complementary components:

1. **UILC Attention Mask.** Regulates interactions among layout, reference, and image tokens to reduce inter-instance interference and ensure accurate instance-region binding.
2. **Anchored 4D-RoPE.** Spatially anchors reference tokens to target regions and introduces an additional positional axis to preserve spatial and frequency information without redundant canvas padding.

Together, these components enable efficient multi-instance generation with improved instance fidelity and spatial controllability.


## 🔧 Environment Setup

```bash
conda create -n control_ref python=3.12
conda activate control_ref
pip install -r requirements.txt
```

## 📥 Model Checkpoints Preparation

```bash
modelscope download black-forest-labs/FLUX.2-klein-9B --local_dir flux2_klein_9b
```


## 🗂️ Download Dataset (Optional)

Download the [IMIG-100K](https://huggingface.co/datasets/ruihangxu/IMIG-100K) dataset from Hugging Face and follow the provided extraction script to extract the dataset into the `imig_100k/` directory.


## 🚀 SFT Training

```bash
sh train_scripts/sft_train.sh
```


## 🚀 DPO Training

Before starting DPO training, you must complete SFT training, as DPO is initialized from the SFT weights.

Convert the DeepSpeed distributed checkpoint into `.safetensors` format using:

```bash
sh scripts/convert2pt.sh
```

In `train_scripts/dpo_train.sh`, set `--sft_transformer_ckpt` to the directory containing the converted `.safetensors` files, then launch DPO training:

```bash
sh train_scripts/dpo_train.sh
```


## 🙏 Acknowledgements

We sincerely thank the authors of [UniCombine](https://github.com/Xuan-World/UniCombine) and [ContextGen](https://github.com/nenhang/ContextGen) for their inspiring work and open-source contributions.


## 📚 Citation
```
@article{yang2025controlref,
    title={ControlRef: Efficient Layout-Guided Multi-Instance Generation via Anchored 4D-RoPE}, 
    author={Yunkai Yang and Yudong Zhang and Xinying Chen and Haoyuan Liang and Yizhuo Niu and Jinshuai Cheng and Kunquan Zhang and Liziyue Fang and Weitao Wan and Runmin Dong},
    journal={arXiv preprint arXiv:2608.06878},
    year={2026}
}
```