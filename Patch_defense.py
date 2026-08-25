import torch
import torch.nn.functional as F
from Common import mean, std
from Patch_attack import generate_patch, apply_patch


def patch_adv_train(
    model,
    train_loader,
    optimizer,
    device,
    nepochs=6,
    patch_size=30,
    scale_range=(0.20, 0.25),
    angle_deg=20,
    bright=0.2,
    position_range=0.6,
    patch_steps=5,
    patch_lr=0.05,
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
            # train patch
            patch = generate_patch(
                patch_size, seed=int(torch.randint(0, 1_000_000, (1,)))
            )
            patch.requires_grad_(True)
            for _ in range(patch_steps):
                # apply the patch and score it
                x_pixel = (images * std + mean).clamp(0, 1)
                x_patch = apply_patch(
                    x_pixel, patch, scale_range, angle_deg, bright, position_range
                )
                logits = model((x_patch - mean) / std)

                real = logits.gather(1, labels[:, None]).squeeze(1)
                other = logits.clone()
                other.scatter_(1, labels[:, None], float("-inf"))
                loss_patch = F.relu(real - other.max(1).values).mean()

                grad = torch.autograd.grad(loss_patch, patch)[0]
                patch = (
                    (patch - patch_lr * grad.sign())
                    .clamp(0, 1)
                    .detach()
                    .requires_grad_(True)
                )
            patch = patch.detach()
            model.train()

            # train with patched images
            x_pixel = (images * std + mean).clamp(0, 1)
            x_patch = apply_patch(
                x_pixel, patch, scale_range, angle_deg, bright, position_range
            )

            optimizer.zero_grad()
            loss_clean = F.cross_entropy(model(images), labels)
            loss_adv = F.cross_entropy(model((x_patch - mean) / std), labels)
            loss = (1 - adv_weight) * loss_clean + adv_weight * loss_adv
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            total += images.size(0)
        print(f"Epoch {epoch+1}/{nepochs}, loss={total_loss/total:.4f}")
    return model
