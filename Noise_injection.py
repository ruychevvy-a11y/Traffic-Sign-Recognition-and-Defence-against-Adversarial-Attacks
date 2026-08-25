import torch
import torch.nn as nn

from Common import device, clip_valid
from SimBA_attack import get_probs_eot, run_simba, SimBA_dct_ef, attack_subset


# add noise to the input
class NoisyModel(nn.Module):
    def __init__(self, model, sigma=0.1):
        super().__init__()
        self.model = model
        self.sigma = sigma

    def forward(self, x):
        if self.sigma > 0:
            noise = torch.randn_like(x) * self.sigma
            # keep pixels in [0,1]
            x = clip_valid(x + noise)
        return self.model(x)


def noise_inject(
    model,
    test_dataset,
    sigma_list=(0.0, 0.05, 0.1, 0.15, 0.20),
    n_eval=5,
    n=1000,
    epsilon=0.2,
):
    sub = attack_subset(model, test_dataset, n=n)

    out = {}
    for sigma in sigma_list:
        defended = NoisyModel(model, sigma=sigma).to(device).eval()
        out[sigma] = run_simba(
            defended,
            sub,
            SimBA_dct_ef,
            batch_size=50,
            n_eval=n_eval,
            epsilon=epsilon,
            max_iters=15000,
            freq_dims=32,
            freq_step=16,
        )
    return out


def clean_accuracy(model, subset, batch_size=50, n_eval=5):
    correct = 0
    total = 0
    for i in range(0, len(subset), batch_size):
        xs, ys = [], []
        for j in range(i, min(i + batch_size, len(subset))):
            x, y = subset[j]
            xs.append(x)
            ys.append(int(y))

        images = torch.stack(xs).to(device)
        labels = torch.tensor(ys, device=device)

        preds = get_probs_eot(model, images, n_eval=n_eval).argmax(1)
        correct += torch.sum(preds == labels).item()
        total += images.shape[0]
    return correct / total


# addaptive attack
class EOTModel(nn.Module):
    def __init__(self, model, k=10):
        super().__init__()
        self.model = model
        self.k = k

    def forward(self, x):
        p = 0
        for _ in range(self.k):
            p = p + torch.softmax(self.model(x), 1)

        out = torch.log(p / self.k + 1e-12)
        return out


# ASR on the deployed defence
def asr_on_deployed(attack_model, defended, attack_sub, epsilon=0.2, n_eval=10):
    _, advs = run_simba(
        attack_model,
        attack_sub,
        SimBA_dct_ef,
        batch_size=50,
        store_adv=True,
        epsilon=epsilon,
        max_iters=15000,
        freq_dims=32,
        freq_step=16,
    )

    fooled = total = 0

    for i in range(0, len(advs), 50):
        chunk = advs[i : i + 50]
        imgs = torch.cat([a for a, _, _ in chunk]).to(device)
        lbls = torch.tensor([l for _, _, l in chunk], device=device)
        pred = get_probs_eot(defended, imgs, n_eval=n_eval).argmax(1)
        fooled += (pred != lbls).sum().item()
        total += len(chunk)
    return fooled / total
