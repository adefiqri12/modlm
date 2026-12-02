import torch


class RawAdamW:
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        self.params = [p for p in params if p.requires_grad]
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_num = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.step_num += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.step_num
        bc2 = 1.0 - b2 ** self.step_num

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad

            # Decoupled weight decay (skip 1D biases and LayerNorm gains)
            if p.ndim >= 2 and self.weight_decay > 0.0:
                p.mul_(1.0 - self.lr * self.weight_decay)

            # First and second moment estimates
            self.m[i].mul_(b1).add_(g, alpha=1.0 - b1)
            self.v[i].mul_(b2).addcmul_(g, g, value=1.0 - b2)

            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2

            p.addcdiv_(m_hat, v_hat.sqrt().add_(self.eps), value=-self.lr)

