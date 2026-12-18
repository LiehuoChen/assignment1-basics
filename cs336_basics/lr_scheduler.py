import math


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:

    # Phase 1: Linear Warmup
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters

    # Phase 2: Cosine Decay
    if it <= cosine_cycle_iters:
        progress = (
            (it - warmup_iters)
            / (cosine_cycle_iters - warmup_iters)
        )

        return min_learning_rate + 0.5 * (
            1 + math.cos(math.pi * progress)
        ) * (max_learning_rate - min_learning_rate)

    # Phase 3: Constant Minimum
    return min_learning_rate