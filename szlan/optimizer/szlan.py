from collections.abc import Callable
from enum import Enum
from math import sqrt

import torch

from szlan.optimizer.opt import Optimizer
from szlan.utils.utils import _ffd_accumulate



class SZLan(Optimizer):

    def __init__(self,
                 x0: torch.Tensor,
                 direction_generator,
                 h: float | Callable[[int], float] = 1e-5,
                 gamma: float | Callable[[int], float] = 0.1,
                 beta: float | Callable[[int], float] = 1.0,
                 batch_size: int | None = None,
                 seed: int = 1231415,
                 device: str = "cpu",
                 only_fd=False,
                 dtype: torch.dtype = torch.float64):
        super().__init__(device=device, dtype=dtype, seed=seed)
        self.x0 = x0
        self.direction_generator = direction_generator

        self.h = h if isinstance(h, Callable) else lambda _: h
        self.gamma = gamma if isinstance(gamma, Callable) else lambda _: gamma
        self.beta = beta if isinstance(beta, Callable) else lambda _: beta
        self.only_fd = only_fd

        n = self.direction_generator.n_directions
        self.batch_size = n if batch_size is None else min(batch_size, n)
        assert self.batch_size > 0, "batch_size must be positive"

        self.k = 0
        self._pos = 0
        self._acc = torch.zeros_like(x0)
        self._y_curr = None
        self._P = None
        self._stop = 0
        self._with_base = False

    def ask(self) -> torch.Tensor:

 #       P = self.direction_generator().to(device=self.x0.device, dtype=self.x0.dtype)
        # stop = min(self._pos + self.batch_size, self.direction_generator.n_directions)
        # P = self.direction_generator.directions(self._pos, stop).to(device=self.x0.device, dtype=self.x0.dtype)
        self._P = self.direction_generator().to(device=self.x0.device, dtype=self.x0.dtype)
#        self._P, self._stop = P, stop
#        self._with_base = self._y_curr is None

        X_next = self.x0.view(1, -1) + self.h(self.k) * self._P
        X_prev = self.x0.view(1, -1) - self.h(self.k) * self._P
        return torch.cat((X_next, X_prev), dim=0)


    def tell(self, X, y) -> bool:

        h_k = self.h(self.k)
        y_next, y_prev = y[:self._P.shape[0]], y[self._P.shape[0]:]

        diff = (y_next.reshape(-1) - y_prev.reshape(-1)) / (2 * h_k)

        grad = diff @ self._P

        n = self.direction_generator.n_directions

        gamma_k = self.gamma(self.k)
        beta_k = self.beta(self.k)
        g_k = self.direction_generator.nrm_const * grad / n
        z_k = torch.randn(self.x0.shape, dtype=self.x0.dtype, device=self.x0.device, generator=self.generator)
        self.x0 = self.x0 - gamma_k * g_k + sqrt(2 * gamma_k / beta_k) * z_k

        self.k += 1
        return g_k