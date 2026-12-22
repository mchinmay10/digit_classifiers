# Digit Classifiers

> **From raw pixels to predictions:** Exploring, building, and benchmarking foundational Neural Network architectures for handwritten digit recognition.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active_Study-success?style=for-the-badge)
![Repo](https://img.shields.io/badge/Repo-mchinmay10%2Fdigit__classifiers-blue?style=for-the-badge)

---

## Overview

`digit_classifiers` is an experimental sandbox and structured study of foundational neural networks applied to image classification. Rather than treating deep learning frameworks as black boxes, this repository breaks down how different model architectures, activation functions, and training loops learn to recognize handwritten digits.

---

## Repository Architecture

| Path | Description | Documentation |
| :--- | :--- | :--- |
| **[`dig_class_01/`](./dig_class_01/)** | First iteration and baseline implementation of the digit classifier pipeline. | [📖 Read Sub-Repo Docs](./dig_class_01/README.md) |
| **[`notes.md`](./notes.md)** | Scratchpad containing mathematical derivations, architecture insights, and training observations. | [📝 View Notes](./notes.md) |
| **[`.gitignore`](./.gitignore)** | Standard exclusions for Python cache, virtual environments, and dataset artifacts. | — |

---

## Core Concepts Explored

* **Forward & Backward Propagation:** Understanding gradient flow, loss landscapes, and weight updates from first principles.
* **Network Topologies:** Comparing baseline Multi-Layer Perceptrons (MLPs) against deeper or convolutional variants across iterations.
* **Preprocessing & Normalization:** Transforming raw grayscale pixel grids into clean, normalized input tensors.
* **Hyperparameter Tuning:** Observing the impact of learning rates, batch sizes, and epochs on convergence stability.

## Links to sub-repositories:
* [scripts/README](https://github.com/mchinmay10/digit_classifiers/tree/main/dig_class_01/scripts)
