import math

import torch


class SyntheticTarget:

    def __init__(self, name, x_star, bounds, lam=1e-3, seed = 1234):
        self.name = name
        self.x_star = x_star
        self.d = x_star.shape[-1]
        self.lam = lam

        self.bounds = bounds
        
        self.generator = torch.Generator(self.x_star.device).manual_seed(seed)

        # low, high = bounds
        # self.lower = torch.full_like(x_star, low)
        # self.upper = torch.full_like(x_star, high)

    def _add_regularization(self, x, fx):
        return fx + self.lam * ((x - self.x_star) ** 2).sum(1)

    def sample(self, n):
        u = torch.rand((n, self.d), dtype=self.x_star.dtype,device=self.x_star.device, generator=self.generator)
        return self.bounds[:, 0] + u * (self.bounds[:, 1] - self.bounds[:, 0])

    def __call__(self, x):
        raise NotImplementedError("Method implemented in subclasses!")


class LipSmoothDissipative(SyntheticTarget):
    r"""
    F(x) = F1(x) + F2(x),  with y = x - x_star, r = ||y||_2.

    F1(x) = A (1 - cos(omega r)) + B r                       (Lipschitz, nonsmooth at x_star)
        |grad F1| <= A*omega + B   =>   L1 = A*omega + B
        (A = 0.9*L1/omega, B = 0.1*L1, so L1 is a direct input)

    F2(x) = mu/2 ||y||^2 + beta * sum_i cos(kappa * y_i)     (smooth, dissipative)
        Hessian = mu I - beta kappa^2 diag(cos(kappa y_i)),
        eigenvalues in [mu - beta kappa^2, mu + beta kappa^2]
        =>  L2 = mu + beta kappa^2
        (mu >= beta*kappa^2 is not required, the bound on |eig| still holds)

    Dissipativity (derivation): grad F2(x) = mu y - beta kappa sin(kappa y).
        <grad F2(x), x> >= mu*(||x||^2/2 - ||x*||^2/2) - beta kappa sqrt(d) ||x||
                        >= (mu/4)||x||^2 - mu||x*||^2/2 - beta^2 kappa^2 d / mu
        =>  m = mu/4,   b = mu ||x*||^2 / 2 + beta^2 kappa^2 d / mu

    The usual quadratic regularization lam*||x - x*||^2 is folded into F2
    (mu_eff = mu + 2*lam), so the constants above stay exact.
    """

    def __init__(self, d, L1=1.0, mu=1e-3, beta=1.0, kappa=2 * math.pi,
                 omega=2 * math.pi, lam=0.0, x_star=None, bound=100.0,
                 dtype=torch.float64, device='cuda', seed=1234):
        if x_star is None:
            x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-bound, bound] for _ in range(d)],
                              dtype=dtype, device=device)
        # lam handled inside F2, so the base-class regularizer is switched off
        super().__init__("LipSmoothDissipative", x_star, bounds=bounds, lam=0.0, seed=seed)

        self.omega, self.kappa, self.beta = omega, kappa, beta
        self.mu = mu + 2.0 * lam                 # effective curvature of F2

        # F1 parameters / Lipschitz constant
        self.L1 = L1
        self.B = 0.1 * L1
        self.A = 0.9 * L1 / omega

        # F2 constants
        self.L2 = self.mu + beta * kappa ** 2
        self.m = self.mu / 4.0
        xs2 = (x_star ** 2).sum().item()
        self.b = self.mu * xs2 / 2.0 + beta ** 2 * kappa ** 2 * d / self.mu

    def F1(self, x):                      # R^d -> R   (batched: (..., d) -> (...))
        y = x - self.x_star
        r = torch.linalg.vector_norm(y, dim=-1)
        return self.A * (1.0 - torch.cos(self.omega * r)) + self.B * r

    def F2(self, x):                      # R^d -> R
        y = x - self.x_star
        return (0.5 * self.mu * (y ** 2).sum(-1)
                + self.beta * torch.cos(self.kappa * y).sum(-1))

    def grad_F2(self, x):                 # R^d -> R^d
        y = x - self.x_star
        return self.mu * y - self.beta * self.kappa * torch.sin(self.kappa * y)

    def __call__(self, x):
        return self.F1(x) + self.F2(x)



class Salomon(SyntheticTarget):
#    BOUNDS = (-100.0, 100.0)

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-100.0, 100.0] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("Salomon", x_star, bounds=bounds, lam=lam, seed=seed)

    def __call__(self, x):
        r = torch.sqrt((x ** 2).sum(1))
        fx = 1.0 - torch.cos(2 * math.pi * r) + 0.1 * r
        return self._add_regularization(x, fx)


class Alpine1(SyntheticTarget):
#    BOUNDS = (-10.0, 10.0)

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-10.0, 10.0] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("Alpine1", x_star, bounds=bounds, lam=lam, seed=seed)

    def __call__(self, x):
        fx = (x * torch.sin(x) + 0.1 * x).abs().sum(1)
        return self._add_regularization(x, fx)


class Ackley(SyntheticTarget):
#    BOUNDS = (-32.768, 32.768)

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-32.768, 32.768] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("Ackley", x_star, bounds=bounds, lam=lam, seed=seed)
        self.a = 20.0
        self.b = 0.2
        self.c = 2 * math.pi

    def __call__(self, x):
        fx = (-self.a * torch.exp(-self.b * torch.sqrt((x ** 2).sum(1) / self.d))
              - torch.exp(torch.cos(self.c * x).sum(1) / self.d)
              + self.a + math.e)
        return self._add_regularization(x, fx)


class Rastrigin(SyntheticTarget):
#    BOUNDS = (-5.12, 5.12)

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-5.12, 5.12] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("Rastrigin", x_star, bounds=bounds, lam=lam, seed=seed)

    def __call__(self, x):
        fx = 10.0 * x.shape[1] + (x ** 2 - 10.0 * torch.cos(2 * math.pi * x)).sum(1)
        return self._add_regularization(x, fx)


class AckleyL1(SyntheticTarget):

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-32.768, 32.768] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("AckleyL1", x_star, bounds=bounds, lam=lam, seed=seed)
        self.a = 20.0
        self.b = 0.2
        self.c = 2 * math.pi

    def __call__(self, x):
        fx = (-self.a * torch.exp(-self.b * x.abs().mean(1))
              - torch.exp(torch.cos(self.c * x).mean(1))
              + self.a + math.e)
        return self._add_regularization(x, fx)


class ZigzagL1(SyntheticTarget):

    def __init__(self, d, lam=1e-3, A=3.0, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-10.0, 10.0] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("ZigzagL1", x_star, bounds=bounds, lam=lam, seed=seed)
        self.A = A

    def __call__(self, x):
        fx = (x.abs() + self.A * (x - torch.round(x)).abs()).sum(1)
        return self._add_regularization(x, fx)





class AckleyCosDiss(SyntheticTarget):
    r"""
    F = F1 + F2
    F1(x) = -ack_a exp(-ack_b mean|x_i|) - exp(mean cos(ack_c x_i)) + ack_a + e
        L1 <= (ack_a*ack_b + e*ack_c) / sqrt(d)
    F2(x) = (c2/2)||x||^2 + beta * sum_i (1 - cos(kappa x_i))
        L2 = c2 + beta kappa^2
        (m, b)-dissipative for 0 < m < c2, b = beta^2 kappa^2 d / (4 (c2 - m))
    Unique global minimizer x* = 0, F(0) = 0.
    """

    def __init__(self, d, c2=2e-3, beta=1e-3, kappa=2 * math.pi, m=None, lam=0.0,
                 dtype=torch.float64, device='cuda', seed=1234):
        if not (c2 > 0 and beta >= 0 and kappa > 0):
            raise ValueError("Need c2 > 0, beta >= 0, kappa > 0")
        m = c2 / 2 if m is None else m
        if not 0 < m < c2:
            raise ValueError("Need 0 < m < c2")

        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-32.768, 32.768]] * d, dtype=dtype, device=device)
        super().__init__("AckleyCosDiss", x_star, bounds=bounds, lam=lam, seed=seed)

        self.ack_a, self.ack_b, self.ack_c = 20.0, 0.2, 2 * math.pi
        self.c2, self.beta, self.kappa = c2, beta, kappa

#        L1 = (self.ack_a * self.ack_b + math.e * self.ack_c) / math.sqrt(d)  # Lip constant of F_1
#        L2 = c2 + beta * kappa ** 2 # Lip constant of grad of F_2

        # dissipativity constants (m_2, b_2)
        self.m = m
        self.b = beta ** 2 * kappa ** 2 * d / (4.0 * (c2 - m))                   

    def F1(self, x):
        t1 = -self.ack_a * torch.exp(-self.ack_b * x.abs().mean(-1))
        t2 = - torch.exp(torch.cos(self.ack_c * x).mean(-1))
        t3 = self.ack_a + math.e

        return t1 + t2 + t3
#                - torch.exp(torch.cos(self.ack_c * x).mean(-1))
#                + self.ack_a + math.e)

    def F2(self, x):
        return 0.5 * self.c2 * (x ** 2).sum(-1) + self.beta * (1.0 - torch.cos(self.kappa * x)).sum(-1)

#    def grad_F2(self, x):
#        return self.c2 * x + self.beta * self.kappa * torch.sin(self.kappa * x)

    def __call__(self, x):
        return self.F1(x) + self.F2(x)

#    def constants(self):
#        return dict(L1=self.L1, L2=self.L2, m=self.m, b=self.b)

class RastriginL1LogDiss(SyntheticTarget):
    r"""
    F = F1 + F2
    F1(x) = sum_i [ A(1 - cos(omega x_i)) + B |x_i| ],  L1 = (A*omega + B) sqrt(d)
    F2(x) = (c/2)||x||^2 - gamma * sum_i log(1 + x_i^2),  0 <= gamma <= c/2
        L2 = c + gamma/4,  (m, b)-dissipative with m = c, b = 2*gamma*d (tight)
    Unique global minimizer x* = 0, F(0) = 0.
    """

    def __init__(self, d, L1=100.0, c=5e-3, gamma=1e-3, omega=2 * math.pi,lam=0.0,
                 bound=5.12, dtype=torch.float64, device='cuda', seed=1234):
        if not (L1 > 0 and c > 0 and 0 <= gamma <= c / 2 and omega > 0):
            raise ValueError("Need L1 > 0, c > 0, 0 <= gamma <= c/2, omega > 0")

        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-bound, bound]] * d, dtype=dtype, device=device)
        super().__init__("RastriginL1LogDiss", x_star, bounds=bounds, lam=lam, seed=seed)

        self.omega, self.c, self.gamma = omega, c, gamma
        self.B = 0.1 * L1 / math.sqrt(d)
        self.A = 0.9 * L1 / (omega * math.sqrt(d))
        self.L1 = L1
        self.L2 = c + gamma / 4.0
        self.m = c
        self.b = 2.0 * gamma * d

    def F1(self, x):
        return (self.A * (1.0 - torch.cos(self.omega * x)) + self.B * x.abs()).sum(-1)

    def F2(self, x):
        return 0.5 * self.c * (x ** 2).sum(-1) - self.gamma * torch.log1p(x ** 2).sum(-1)

    def grad_F2(self, x):
        return self.c * x - 2.0 * self.gamma * x / (1.0 + x ** 2)

    def __call__(self, x):
        return self.F1(x) + self.F2(x)

    def constants(self):
        return dict(L1=self.L1, L2=self.L2, m=self.m, b=self.b)


class TakagiL1(SyntheticTarget):
    # Truncated Takagi (blancmange) curve plus an L1 tilt, summed over coordinates:
    # f(x) = sum_i [ sum_{k=0}^{K} 2^{-k} * dist(2^k x_i, Z) + 0.1*|x_i| ]
    # Self-similar sawtooth: kinks at every dyadic rational j / 2^k (k <= K), local minima at the
    # integers (value 0.1*|n|), global minimum f = 0 at x = 0. Valid for any d >= 1.

    def __init__(self, d, lam=1e-3, K=4, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-5.0, 5.0] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("TakagiL1", x_star, bounds=bounds, lam=lam, seed=seed)
        k = torch.arange(K + 1, dtype=dtype, device=device)
        self.freq = 2.0 ** k          # 2^k
        self.weight = 2.0 ** (-k)     # 2^{-k}

    def __call__(self, x):
        y = x.unsqueeze(-1) * self.freq                      # (n, d, K+1)
        takagi = ((y - torch.round(y)).abs() * self.weight).sum(-1)   # (n, d)
        fx = (takagi + 0.1 * x.abs()).sum(1)
        return self._add_regularization(x, fx)
    
class NesterovChebyshevRosenbrock(SyntheticTarget):
    # f(x) = 1/4 |x_1 - 1| + sum_{i=1}^{d-1} | x_{i+1} - 2|x_i| + 1 |
    # Nesterov's non-smooth Rosenbrock: min f = 0 at x = (1, ..., 1); requires d >= 2.

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        assert d >= 2, "NesterovChebyshevRosenbrock requires d >= 2"
        x_star = torch.ones((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-5.0, 5.0] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("NesterovChebyshevRosenbrock", x_star, bounds=bounds, lam=lam, seed=seed)

    def __call__(self, x):
        fx = 0.25 * (x[:, 0] - 1.0).abs() \
             + (x[:, 1:] - 2.0 * x[:, :-1].abs() + 1.0).abs().sum(1)
        return self._add_regularization(x, fx)

class YangN2(SyntheticTarget):
    # f(x) = (sum_i |x_i|) * exp(-sum_i sin(x_i^2))
    # Standard Xin-She Yang N.2 benchmark. Non-smooth at x_i = 0 (kink from |x_i|),
    # highly multimodal from the sin(x^2) term, global minimum f = 0 at x = 0. Valid for any d >= 1.

    def __init__(self, d, lam=1e-3, dtype=torch.float64, device='cuda', seed=1234):
        x_star = torch.zeros((1, d), dtype=dtype, device=device)
        bounds = torch.tensor([[-5, 5] for _ in range(d)], dtype=dtype, device=device)
        super().__init__("YangN2", x_star, bounds=bounds, lam=lam, seed=seed)

    def __call__(self, x):
        fx = x.abs().sum(1) * torch.exp(-(torch.sin(x ** 2)).sum(1))
        return self._add_regularization(x, fx)

TARGETS = {
    'ackley': Ackley,
    'rastrigin': Rastrigin,
    'alpine1': Alpine1,
    'zigzag_l1': ZigzagL1,
    'ackley_cos_diss': AckleyCosDiss,
    'ackley_l1': AckleyL1,
    'rastrigin_l1_logdiss': RastriginL1LogDiss,
    'nesterov_rosenbrock': NesterovChebyshevRosenbrock,
    'yang_n2': YangN2,
    'takagi_l1': TakagiL1,
    'lsd': LipSmoothDissipative
}
 