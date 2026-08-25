import torch
import torch.nn.functional as F

from Common import mean, std


def PGD(model, images, labels, epsilon=1.5, alpha=0.4, steps=7):
    x = (images * std + mean).clamp(0, 1)
    B = x.shape[0]

    delta = torch.randn_like(x)
    delta = delta / (delta.view(B, -1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
    delta = delta * epsilon * torch.rand(B, 1, 1, 1, device=x.device)
    delta = ((x + delta).clamp(0, 1) - x).detach()
    delta.requires_grad_(True)

    for _ in range(steps):
        adv_norm = ((x + delta) - mean) / std
        loss = F.cross_entropy(model(adv_norm), labels)
        grad = torch.autograd.grad(loss, delta)[0]

        g = grad / (grad.view(B, -1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
        delta = delta + alpha * g

        d_norm = delta.view(B, -1).norm(dim=1).view(-1, 1, 1, 1)
        delta = delta * torch.clamp(epsilon / (d_norm + 1e-12), max=1.0)

        delta = ((x + delta).clamp(0, 1) - x).detach()
        delta.requires_grad_(True)

    adv_norm = ((x + delta).clamp(0, 1) - mean) / std
    return adv_norm.detach()


# adversarial training
def adv_train(
    model,
    train_loader,
    optimizer,
    device,
    nepochs=3,
    epsilon=1.5,
    alpha=0.4,
    steps=7,
    adv_weight=0.5,
):
    for epoch in range(nepochs):
        model.train()
        total_loss = 0.0
        total = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            model.eval()
            adv = PGD(model, images, labels, epsilon, alpha, steps)
            model.train()

            optimizer.zero_grad()
            loss_clean = F.cross_entropy(model(images), labels)
            loss_adv = F.cross_entropy(model(adv), labels)
            loss = (1 - adv_weight) * loss_clean + adv_weight * loss_adv
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            total += images.size(0)
        print(f"Epoch {epoch+1}/{nepochs}, loss={total_loss/total:.4f}")
    return model
