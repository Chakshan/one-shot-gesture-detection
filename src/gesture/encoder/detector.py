"""Checkpoint inference for continuous detection (ported from the exp branch)."""

from collections.abc import Mapping

import numpy as np
import torch

from gesture.config import FPS
from gesture.data.recording import Recording
from gesture.encoder.settings import EncoderSettings
from gesture.evaluation import Demo


class EncoderDetector:
    """Embed a demo once and compare it with trailing, demo-length stream windows.

    Uses the checkpoint's featurizer, headroom and length cap. Presence filtering and
    event triggering belong to the shared evaluator, not the model.
    """

    def __init__(self, model: torch.nn.Module, settings: EncoderSettings,
                 device: torch.device | None = None, batch_size: int = 256) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = device or next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.settings, self.batch_size = settings, batch_size
        self.gestures: tuple[str, ...] = ()
        self.templates: list[tuple[float, torch.Tensor]] = []

    @torch.inference_mode()
    def _embed(self, rec: Recording, ends: np.ndarray, seconds: float) -> torch.Tensor:
        feats, mask = self.settings.featurizer(rec, ends, seconds)
        self.model.eval()
        return self.model(torch.from_numpy(feats).to(self.device), torch.from_numpy(mask).to(self.device))

    @torch.inference_mode()
    def register(self, demos: Mapping[str, Demo]) -> None:
        self.gestures = tuple(demos)
        self.templates = []
        for rec, start, end in demos.values():
            seconds = min(self.settings.window_headroom * (end - start) / FPS, self.settings.max_window_s)
            self.templates.append((seconds, self._embed(rec, np.array([end]), seconds)))

    @torch.inference_mode()
    def score(self, rec: Recording, ends: np.ndarray) -> np.ndarray:
        ends = np.asarray(ends).reshape(-1)
        distances = np.empty((len(ends), len(self.templates)), dtype=np.float32)
        for k, (seconds, prototype) in enumerate(self.templates):
            for a in range(0, len(ends), self.batch_size):
                z = self._embed(rec, ends[a:a + self.batch_size], seconds)
                distances[a:a + len(z), k] = torch.linalg.vector_norm(z - prototype, dim=-1).cpu().numpy()
        return distances
