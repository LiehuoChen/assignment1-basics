import math
import torch


class AdamW(torch.optim.Optimizer):

    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }

        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:

                if param.grad is None:
                    continue

                grad = param.grad
                state = self.state[param]

                # Initialize optimizer state
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(param)
                    state["v"] = torch.zeros_like(param)

                state["step"] += 1

                t = state["step"]
                m = state["m"]
                v = state["v"]

                # First moment
                m.mul_(beta1).add_(
                    grad, alpha=1 - beta1
                )

                # Second moment
                v.mul_(beta2).addcmul_(
                    grad, grad, value=1 - beta2
                )

                # Bias correction
                adjusted_lr = (
                    lr * math.sqrt(1 - beta2 ** t)
                    / (1 - beta1 ** t)
                )

                # Parameter update
                param.addcdiv_(
                    m,
                    v.sqrt().add_(eps),
                    value=-adjusted_lr,
                )

                # Weight decay
                param.mul_(1 - lr * weight_decay)

        return loss