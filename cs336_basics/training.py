from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.gradient_clipping import gradient_clipping


def train_step(model, optimizer, inputs, targets):

    model.train()

    optimizer.zero_grad()

    # Forward
    logits = model(inputs)

    # Compute loss
    loss = cross_entropy(logits, targets)

    # Backward
    loss.backward()

    # Gradient clipping
    gradient_clipping(model.parameters(), 1.0)

    # Update parameters
    optimizer.step()

    return loss.item()