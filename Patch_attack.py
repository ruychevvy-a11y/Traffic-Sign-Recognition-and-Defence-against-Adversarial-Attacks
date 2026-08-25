import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from Common import device, mean, std


def generate_patch(patch_size=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    patch = torch.rand(1, 3, patch_size, patch_size, generator=g)
    return patch.to(device)


def load_subset(subset):
    # X: images, Y: labels
    X = torch.stack([subset[i][0] for i in range(len(subset))]).to(device)
    Y = torch.tensor([int(subset[i][1]) for i in range(len(subset))], device=device)
    return X, Y


# position_range: 1.0 = random position, 0.0 = fixed centre
def affine_matrix(B, scale_range, angle_deg, device, position_range=0.6):
    # random scale and angle per image
    s = torch.empty(B, device=device).uniform_(scale_range[0], scale_range[1])
    ang = (
        torch.empty(B, device=device).uniform_(-angle_deg, angle_deg) * math.pi / 180.0
    )
    limit = (1 - s) * position_range

    # rotation and scaling
    cos, sin = torch.cos(ang), torch.sin(ang)
    a11, a12 = cos / s, sin / s
    a21, a22 = -sin / s, cos / s

    # random patch center
    x_c = (torch.rand(B, device=device) * 2 - 1) * limit
    y_c = (torch.rand(B, device=device) * 2 - 1) * limit

    # translation, (x_c, y_c) maps back to the patch centre (0,0)
    t1 = -(a11 * x_c + a12 * y_c)
    t2 = -(a21 * x_c + a22 * y_c)
    m = torch.zeros(B, 2, 3, device=device)
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = a11, a12, t1
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = a21, a22, t2
    return m


def apply_patch(x_pixel, patch, scale_range, angle_deg, bright, position_range):
    B, C, H, W = x_pixel.shape
    device = x_pixel.device
    patch_b = patch.expand(B, -1, -1, -1)

    # generate affine grid and warp patch with mask
    mask_b = torch.ones(B, 1, patch.shape[-2], patch.shape[-1], device=device)
    matrix = affine_matrix(B, scale_range, angle_deg, device, position_range)
    grid = F.affine_grid(matrix, [B, C, H, W], align_corners=False)
    patch_full = F.grid_sample(patch_b, grid, padding_mode="zeros", align_corners=False)
    mask_full = F.grid_sample(mask_b, grid, padding_mode="zeros", align_corners=False)

    # brightness
    if bright > 0:
        bri = torch.empty(B, 1, 1, 1, device=device).uniform_(1 - bright, 1 + bright)
        patch_full = (patch_full * bri).clamp(0, 1)

    mask_full = (mask_full > 0.5).float()
    total = (1 - mask_full) * x_pixel + mask_full * patch_full
    return total


def train_patch(
    model,
    subset,
    patch_size=24,
    scale_range=(0.20, 0.25),
    angle_deg=15,
    bright=0.2,
    iters=600,
    lr=0.01,
    batch_size=50,
    position_range=0.4,
    seed=0,
    show_loss=True,
):

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)

    X, Y = load_subset(subset)
    N = X.shape[0]
    patch = generate_patch(patch_size, seed).requires_grad_(True)
    opt = torch.optim.Adam([patch], lr=lr)
    losses = []

    for _ in range(iters):
        idx = torch.randint(0, N, (batch_size,), device=device)
        x, y = X[idx], Y[idx]
        x_pixel = (x * std + mean).clamp(0, 1)
        x_patch = apply_patch(
            x_pixel, patch, scale_range, angle_deg, bright, position_range
        )
        logits = model((x_patch - mean) / std)

        real = logits.gather(1, y[:, None]).squeeze(1)
        other = logits.clone()
        other.scatter_(1, y[:, None], float("-inf"))
        loss = F.relu(real - other.max(1).values).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()
        patch.data.clamp_(0, 1)
        losses.append(loss.item())

    # loss curve
    if show_loss:
        plt.figure(figsize=(4, 2.5))
        plt.plot(losses)
        plt.xlabel("iter")
        plt.ylabel("loss")
        plt.title("patch training loss")
        plt.tight_layout()
        plt.show()

    return patch.detach()


@torch.no_grad()
def evaluate_patch(
    model,
    subset,
    patch,
    scale_range=(0.20, 0.25),
    angle_deg=15,
    bright=0.2,
    batch_size=50,
    position_range=0.4,
    seed=123,
    printed=True,
):
    model.eval()
    torch.manual_seed(seed)
    X, Y = load_subset(subset)
    N = X.shape[0]
    fooled = 0
    total = 0

    for i in range(0, N, batch_size):
        # apply the patch to the batch
        x = X[i : i + batch_size]
        y = Y[i : i + batch_size]
        x_pixel = (x * std + mean).clamp(0, 1)
        x_patch = apply_patch(
            x_pixel, patch, scale_range, angle_deg, bright, position_range
        )
        pred = model((x_patch - mean) / std).argmax(1)
        fooled += (pred != y).sum().item()
        total += x.shape[0]

    asr = fooled / total
    if printed:
        print(f"ASR: {asr*100:.2f}%")

    result = {"ASR": asr}
    return result


def show_patch(model, subset, patch, n_show=5, seed=123, **eot):
    torch.manual_seed(seed)
    X, Y = load_subset(subset)
    x_pixel = (X * std + mean).clamp(0, 1)
    x_patch = apply_patch(x_pixel, patch, **eot)
    with torch.no_grad():
        pred = model((x_patch - mean) / std).argmax(1)

    # pick fooled examples
    sel = (pred != Y).nonzero(as_tuple=True)[0]
    idx = sel[torch.randperm(sel.shape[0])[:n_show]]
    n = idx.shape[0]
    y, pred, x_patch = Y[idx], pred[idx], x_patch[idx]

    _, axes = plt.subplots(1, n + 1, figsize=(2 * (n + 1), 2.4))
    axes[0].imshow(patch.detach().cpu()[0].permute(1, 2, 0).numpy())
    axes[0].set_title("patch", fontsize=9)
    axes[0].axis("off")

    for k in range(n):
        img = x_patch[k].detach().cpu().permute(1, 2, 0).numpy()
        axes[k + 1].imshow(img)
        axes[k + 1].set_title(f"true={y[k].item()}\npred={pred[k].item()}", fontsize=8)
        axes[k + 1].axis("off")
    plt.tight_layout()
    plt.show()


@torch.no_grad()
def patch_accuracy(
    model,
    subset,
    patch,
    scale_range=(0.25, 0.35),
    angle_deg=15,
    bright=0.2,
    position_range=0.4,
    batch_size=50,
    seed=123,
):
    model.eval()
    torch.manual_seed(seed)
    X, Y = load_subset(subset)
    correct = 0
    total = 0

    for i in range(0, X.shape[0], batch_size):
        x = X[i : i + batch_size]
        y = Y[i : i + batch_size]

        x_pixel = (x * std + mean).clamp(0, 1)
        x_patch = apply_patch(
            x_pixel, patch, scale_range, angle_deg, bright, position_range
        )

        pred = model((x_patch - mean) / std).argmax(1)
        correct += (pred == y).sum().item()
        total += x.shape[0]
    return correct / total
