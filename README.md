# A Unifying Framework for Concept-Based Representational Similarity

This repository contains the source code for the paper ["A Unifying Framework for Concept-Based Representational Similarity"](https://arxiv.org/abs/TODO), under review at NeurIPS 2026.

## Paper Overview

This work investigates the effect of different regularization schemes for training coupled SAEs (CoSAEs). It unifies [crosscoders](https://www.transformer-circuits.pub/2024/crosscoders/index.html), [Universal SAEs](https://arxiv.org/abs/2502.03714), and [SAE-Aligned](https://github.com/Parabrele/IsoEnergy). Crucially, alignment splits at the levels of concept-space and latent-space, with both being desirable for different reasons.

Along with this general framework to train CoSAEs, we also provide a systematic benchmark (InterVench), relying on intervention-based metrics from [SAE-Bench](https://github.com/adamkarvonen/SAEBench) and extending them to evaluate alignment quality. It relies on quantitative and causal metrics. No handwavy "oh this super noisy attribution map kind of looks like it focuses on the snout of the cat". No AutoInterp.

We also port the benchmark from the language to the vision domain.

We consider alignment along two axes. The first axis is latent-space (USAE) vs concept-space (crosscoder, SAE-A) alignment, and the second axis is instance-wise (all) vs distributional (SAE-A kind of but not really) alignment. For completeness, we also include coupling through cycle consistency, though it is consistently useless or even harmful.

TODO : Table Benchmark results

## Repository Structure

The source code found in `src/` can be used to reproduce the main experiments in the paper. They are organized as follows:
- `losses.py`: copy of the `overcomplete` library's loss file with added losses for SAE training. Also contains some helper code from `LeJEPA` for distributional losses.
- `train.py`: copy of the `overcomplete` library's training script with added options for training of CoSAEs.
- `utils.py`: utility functions for data loading, preprocessing, and evaluation. Beyond this point lies forbidden sorcery and horrors stitched together by desperate hands. The sanity of those who dare venture into this file cannot be guaranteed.
- `InterVench.py` and `InterVench_utils.py`: code for the InterVench benchmark, which extends SAE-Bench (1) with new metrics and (2) to evaluate alignment quality of CoSAEs.

A demo Jupyter notebook `demo.ipynb` is also provided to illustrate how to use the code for training and evaluating SAEs on vision and vision-language embeddings, and replicates some of the results from the paper.

**Note :** *All paths and setups are relative to my local environment.*

## Requirements

You can find a list of requirements in `requirements.txt`. We recommend using a virtual environment to install the dependencies.

## Citation

If you find this work useful in your research and use coupled concept-based decompositions, please consider citing our paper:

```bibtex
...
```