# 07. Источники

## Основные статьи

- **AQLM (главная)** — Egiazarian, Panferov, Kuznedelev, Frantar, Babenko, Alistarh. *Extreme Compression of Large Language Models via Additive Quantization*. ICML 2024.
  - arXiv: https://arxiv.org/abs/2401.06118
  - HTML: https://arxiv.org/html/2401.06118v2
  - PMLR: https://proceedings.mlr.press/v235/egiazarian24a.html
  - Yandex Research страница: https://research.yandex.com/publications/extreme-compression-of-large-language-models-via-additive-quantization

- **PV-Tuning** — Malinovskii et al. *PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression*. NeurIPS 2024 (oral).
  - arXiv: https://arxiv.org/abs/2405.14852
  - PDF: https://arxiv.org/pdf/2405.14852
  - OpenReview: https://openreview.net/forum?id=YvA8UF0I37
  - Burlachenko summary: https://burlachenkok.github.io/PV-Tuning/

- **Оригинальный Additive Quantization** — Babenko & Lempitsky. *Additive Quantization for Extreme Vector Compression*. CVPR 2014.

## Связанные методы

- **GPTQ** — Frantar et al., arXiv:2210.17323
- **SpQR** — Dettmers, Svirschevski et al., arXiv:2306.03078
- **QuIP** — Chee et al., arXiv:2307.13304
- **QuIP#** — Tseng et al., arXiv:2402.04396
- **SqueezeLLM** — Kim et al., arXiv:2306.07629
- **OmniQuant** — Shao et al., arXiv:2308.13137
- **AWQ** — Lin et al., arXiv:2306.00978
- **QTIP** — Tseng et al., NeurIPS 2024 — arXiv:2406.11235
- **VPTQ** — Liu et al., EMNLP 2024 — https://aclanthology.org/2024.emnlp-main.467.pdf
- **HIGGS** — NAACL 2025 — https://aclanthology.org/2025.naacl-long.543.pdf, arXiv:2411.17525
- **CommVQ** (KV cache, additive VQ) — Apple ML, ICML 2025 — arXiv:2506.18879
- **EfficientQAT** — arXiv:2407.11062
- **LeanQuant** — ICLR 2025 — https://proceedings.iclr.cc/paper_files/paper/2025/file/57ccc284de6f060c8dcde8f9352f70a5-Paper-Conference.pdf
- **LLM-MQ** mixed-precision — https://nicsefc.ee.tsinghua.edu.cn//nics_file/pdf/5c805adc-b555-499f-9882-5ca35ce674b5.pdf
- **MoPEQ** (MoE mixed-precision) — arXiv:2509.02512
- **Mixed-precision quantization survey** — arXiv:2510.16805

## Код и репозитории

- Официальный AQLM/PV-Tuning: https://github.com/Vahe1994/AQLM
  - ветка `pv-tuning`: https://github.com/Vahe1994/AQLM/tree/pv-tuning
- HuggingFace организация (50+ checkpoints): https://huggingface.co/ISTA-DASLab
- QTIP: https://github.com/Cornell-RelaxML/qtip
- CommVQ: https://github.com/UMass-Embodied-AGI/CommVQ
- vector-quantize-pytorch (общий VQ-зоопарк): https://github.com/lucidrains/vector-quantize-pytorch

## Документация и интеграции

- HF Transformers — AQLM quantization: https://huggingface.co/docs/transformers/main/en/quantization/aqlm
- PEFT + AQLM (LoRA): https://huggingface.co/docs/peft/v0.10.0/developer_guides/quantization
- vLLM issue (status): https://github.com/vllm-project/vllm/issues/3439
- TGI issue (status): https://github.com/huggingface/text-generation-inference/issues/1699
- HF Transformers AQLM doc source: https://github.com/huggingface/transformers/blob/main/docs/source/en/quantization/aqlm.md

## Блоги и обзоры

- Pierre Lienhart, "The AQLM Quantization Algorithm, Explained" (TDS): https://towardsdatascience.com/the-aqlm-quantization-algorithm-explained-8cf33e4a783e/
- Vladimir Malinovskii (Yandex), "The Evolution of Extreme LLM Compression: From QuIP to AQLM with PV-Tuning" (Medium): https://medium.com/yandex/the-evolution-of-extreme-llm-compression-from-quip-to-aqlm-with-pv-tuning-19c44b91af96
- Kaitchup, "Run a 7.7x Smaller Mixtral-8x7B on Your GPU with AQLM 2-bit": https://kaitchup.substack.com/p/run-a-77x-smaller-mixtral-8x7b-on
- Kaitchup, "Fine-tune Mixtral-8x7B Quantized with AQLM": https://kaitchup.substack.com/p/fine-tune-mixtral-8x7b-quantized
- Yandex Research, ICML 2024 accepted papers: https://research.yandex.com/blog/papers-accepted-to-icml-2024
- Demo Colab notebook: https://colab.research.google.com/drive/1-xZmBRXT5Fm3Ghn4Mwa2KRypORXb855X

## Обсуждения и community

- LocalLLaMA reddit threads (поиск по «AQLM») — обсуждения практической применимости.
- LLM-Tracker Quantization Overview: https://llm-tracker.info/research/Quantization-Overview
- Maarten Grootendorst, "Which Quantization Method is Right for You?": https://newsletter.maartengrootendorst.com/p/which-quantization-method-is-right
- "A Comparison of 5 Quantization Methods for LLMs" (Kaitchup): https://kaitchup.substack.com/p/a-comparison-of-5-quantization-methods

## Видео и презентации

- ICML 2024 oral / Yandex Research talk (см. youtube.com по «AQLM Egiazarian»).
- NeurIPS 2024 PV-Tuning oral talk: https://deep-diver.github.io/neurips2024/oral-large-language-models/yva8uf0i37/

## Личные страницы авторов

- Vage Egiazarian: https://vahe1994.github.io/
- Dan Alistarh (IST Austria): https://ist.ac.at/en/research/alistarh-group/
- Elias Frantar (см. соавтор GPTQ/SparseGPT): https://eliasfrantar.com/
- Artem Babenko: https://research.yandex.com/people/89668
