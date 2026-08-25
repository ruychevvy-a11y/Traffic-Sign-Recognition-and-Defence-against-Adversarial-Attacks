import math
import random
import statistics
import torch
from torch.utils.data import Subset
from Common import device, mean, std, clip_valid


def attack_subset(model, dataset, n=200, seed=0):
    model.eval()
    indices = list(range(len(dataset)))
    random.Random(seed).shuffle(indices)

    picked = []
    with torch.no_grad():
        for idx in indices:
            image, label = dataset[idx]
            image = image.unsqueeze(0).to(device)
            # keep only the correctly classified images
            if model(image).argmax(1).item() == int(label):
                picked.append(idx)
            if len(picked) >= n:
                break
    return Subset(dataset, picked)


def log_pro(probs, labels):
    eps_log = 1e-12
    B = probs.shape[0]
    arange = torch.arange(B, device=probs.device)
    log_p = torch.log(probs + eps_log)
    true_pro = log_p[arange, labels]

    # max for second class
    mask = log_p.clone()
    mask[arange, labels] = -float("inf")
    second_pro = mask.max(1).values

    margin = true_pro - second_pro
    return margin


def get_probs(model, image):
    model.eval()
    with torch.no_grad():
        outputs = model(image)
        probs = torch.softmax(outputs, 1)
    return probs


# EOT evaluation, average the softmax over n_eval noisy passes
@torch.no_grad()
def get_probs_eot(model, images, n_eval=20):
    probs_sum = None
    for _ in range(n_eval):
        p = get_probs(model, images)
        if probs_sum is None:
            probs_sum = p
        else:
            probs_sum = probs_sum + p
    return probs_sum / n_eval


def run_simba(
    model, subset, SimBA_func, batch_size=50, store_adv=False, n_eval=None, **kwargs
):
    success_counts = 0
    queries_list = []
    L2_list = []
    success_list = []
    total_advs = []

    for i in range(0, len(subset), batch_size):
        xs = []
        ys = []
        for j in range(i, min(i + batch_size, len(subset))):
            x, y = subset[j]
            xs.append(x)
            ys.append(int(y))
        images = torch.stack(xs).to(device)
        labels = torch.tensor(ys, device=device)

        img_adv, queries, success = SimBA_func(model, images, labels, **kwargs)

        if n_eval is not None:
            success = get_probs_eot(model, img_adv, n_eval=n_eval).argmax(1) != labels

        success_counts += int(success.sum().item())
        queries_list.extend(queries.tolist())
        success_list.extend(success.tolist())

        a = (img_adv * std + mean).clamp(0, 1)
        b = (images * std + mean).clamp(0, 1)
        L2_list.extend((a - b).flatten(1).norm(dim=1).tolist())
        if store_adv:
            for k in range(images.shape[0]):
                total_advs.append(
                    (
                        img_adv[k : k + 1].cpu(),
                        images[k : k + 1].cpu(),
                        labels[k].item(),
                    )
                )

    # L2 and queries
    asr = success_counts / len(subset)
    succ_L2 = [l for l, s in zip(L2_list, success_list) if s]
    succ_query = [q for q, s in zip(queries_list, success_list) if s]
    avg_L2 = sum(succ_L2) / len(succ_L2) if succ_L2 else float("nan")
    median_queries = statistics.median(succ_query) if succ_query else float("nan")

    print(
        f"ASR:{asr*100:.2f}%, median queries:{median_queries:.0f}, avg L2: {avg_L2:.4f}"
    )
    result = {"ASR": asr, "median_queries": median_queries, "avg_L2": avg_L2}
    if store_adv:
        return result, total_advs
    return result


def SimBA_pixel(model, images, labels, max_iters=15000, epsilon=0.2):
    img_adv = images.clone()
    dev = img_adv.device
    B = img_adv.shape[0]
    n_dims = img_adv[0].numel()
    arange = torch.arange(B, device=dev)

    perm = torch.stack([torch.randperm(n_dims, device=dev) for _ in range(B)])
    current = get_probs(model, img_adv)
    last_prob = log_pro(current, labels)
    queries = torch.ones(B, device=dev)
    success = current.argmax(1) != labels
    for i in range(min(n_dims, max_iters)):
        if success.all():
            break

        # one step
        active = ~success
        diff = torch.zeros(B, n_dims, device=dev)
        diff[arange, perm[:, i]] = epsilon
        diff = diff.view_as(img_adv)

        # try -epsilon
        p_left = get_probs(model, img_adv - diff)
        queries += active.float()
        effective_left = active & (log_pro(p_left, labels) < last_prob)

        # try +epsilon if left failed
        need_right = active & ~effective_left
        p_right = get_probs(model, img_adv + diff)
        queries += need_right.float()
        effective_right = need_right & (log_pro(p_right, labels) < last_prob)

        # apply effective one
        L = effective_left.view(-1, 1, 1, 1).float()
        R = effective_right.view(-1, 1, 1, 1).float()
        img_adv = clip_valid(img_adv - diff * L + diff * R)

        # update probs and success
        current[effective_left] = p_left[effective_left]
        current[effective_right] = p_right[effective_right]
        last_prob = log_pro(current, labels)
        success = current.argmax(1) != labels

    return img_adv, queries, success


# DCT matrix for low-frequency perturbation
def dct_matrix(H, device):
    # n: pixel indices, k: frequency indices
    n = torch.arange(H).float()
    k = n.view(-1, 1)
    DCT = torch.cos(math.pi / H * (n + 0.5) * k)
    DCT[0] = DCT[0] / math.sqrt(2)
    DCT = DCT * math.sqrt(2.0 / H)
    return DCT.to(device)


def SimBA_dct(model, images, labels, max_iters=15000, epsilon=0.2, freq_dims=16):
    img_adv = images.clone()
    B = img_adv.shape[0]
    H = img_adv.shape[-1]
    DCT = dct_matrix(H, img_adv.device)

    coords = [
        (c, i, j) for c in range(3) for i in range(freq_dims) for j in range(freq_dims)
    ]
    random.shuffle(coords)
    current = get_probs(model, img_adv)
    last_prob = log_pro(current, labels)
    queries = torch.ones(B, device=img_adv.device)
    success = current.argmax(1) != labels
    for c, i, j in coords[:max_iters]:
        if success.all():
            break

        active = ~success
        basis = torch.outer(DCT[i], DCT[j])
        diff = torch.zeros_like(img_adv)
        diff[:, c] = basis * epsilon

        p_left = get_probs(model, img_adv - diff)
        queries += active.float()
        effective_left = active & (log_pro(p_left, labels) < last_prob)

        need_right = active & ~effective_left
        p_right = get_probs(model, img_adv + diff)
        queries += need_right.float()
        effective_right = need_right & (log_pro(p_right, labels) < last_prob)

        L = effective_left.view(-1, 1, 1, 1).float()
        R = effective_right.view(-1, 1, 1, 1).float()
        img_adv = clip_valid(img_adv - diff * L + diff * R)

        current[effective_left] = p_left[effective_left]
        current[effective_right] = p_right[effective_right]
        last_prob = log_pro(current, labels)
        success = current.argmax(1) != labels

    return img_adv, queries, success


def SimBA_dct_ef(
    model, images, labels, max_iters=15000, epsilon=0.2, freq_dims=16, freq_step=8
):
    img_adv = images.clone()
    B = img_adv.shape[0]
    H = img_adv.shape[-1]
    DCT = dct_matrix(H, img_adv.device)
    current = get_probs(model, img_adv)
    last_prob = log_pro(current, labels)
    queries = torch.ones(B, device=img_adv.device)
    success = current.argmax(1) != labels

    def coords_ef(low, high):
        coord = [
            (c, i, j)
            for c in range(3)
            for i in range(high)
            for j in range(high)
            if max(i, j) >= low
        ]
        random.shuffle(coord)
        return coord

    used = 0
    low, high = 0, min(freq_dims, H)
    while used < max_iters and not success.all() and low < H:
        for c, i, j in coords_ef(low, high):
            if success.all() or used >= max_iters:
                break
            used += 1

            active = ~success
            basis = torch.outer(DCT[i], DCT[j])
            diff = torch.zeros_like(img_adv)
            diff[:, c] = basis * epsilon

            p_left = get_probs(model, img_adv - diff)
            queries += active.float()
            effective_left = active & (log_pro(p_left, labels) < last_prob)

            need_right = active & ~effective_left
            p_right = get_probs(model, img_adv + diff)
            queries += need_right.float()
            effective_right = need_right & (log_pro(p_right, labels) < last_prob)

            L = effective_left.view(-1, 1, 1, 1).float()
            R = effective_right.view(-1, 1, 1, 1).float()
            img_adv = clip_valid(img_adv - diff * L + diff * R)

            current[effective_left] = p_left[effective_left]
            current[effective_right] = p_right[effective_right]
            last_prob = log_pro(current, labels)
            success = current.argmax(1) != labels

        # if exhausted band, widen it by freq_step
        low, high = high, min(high + freq_step, H)
    return img_adv, queries, success
