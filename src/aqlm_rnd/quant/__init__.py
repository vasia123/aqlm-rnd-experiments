"""Trainable AQLM wrappers — позволяют backprop через codebooks/scales.

Назначение: aqlm pip-пакет содержит inference-only CUDA kernels без backward
для codebooks. Для KD-PV+ (Phase 1) и других fine-tune экспериментов
нужны differentiable модули. Эти wrappers делают явный dequantize через
PyTorch ops — медленнее CUDA-kernel, но автоматический grad.
"""
