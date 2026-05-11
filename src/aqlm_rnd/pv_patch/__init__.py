"""Drop-in патчи для PV-Tuning из AQLM upstream.

Точка интеграции — `compute_loss_on_batch` в `AQLM_upstream/finetune.py`.
Наш модуль предоставляет совместимую сигнатуру с расширенным KD-loss.
"""
