import torch
import matplotlib.pyplot as plt

from Common import device, mean, std, clip_valid
from Patch_attack import load_subset, apply_patch


def compare_variants_bar(results_map, eps_list):
    names = list(results_map.keys())
    for eps in eps_list:
        asr_list = [results_map[n][eps]["ASR"] * 100 for n in names]
        mq_list = [results_map[n][eps]["median_queries"] for n in names]
        L2_list = [results_map[n][eps]["avg_L2"] for n in names]

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        fig.suptitle(f"epsilon = {eps}")
        axes[0].bar(names, asr_list)
        axes[0].set_title("Attack Success Rate")
        axes[0].set_ylabel("ASR (%)")
        axes[1].bar(names, mq_list)
        axes[1].set_title("Median Queries")
        axes[1].set_ylabel("queries")
        axes[2].bar(names, L2_list)
        axes[2].set_title("Average L2")
        axes[2].set_ylabel("L2")

        for ax, vals in zip(axes, [asr_list, mq_list, L2_list]):
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
        plt.tight_layout()
        plt.show()


def show_perturbation_compare(advs_map, eps, idx, amp=5.0):
    mean_c, std_c = mean.cpu(), std.cpu()
    names = list(advs_map.keys())
    _, image0, label0 = advs_map[names[0]][eps][idx]
    org = (image0 * std_c + mean_c).clamp(0, 1)[0]

    n = len(names)
    _, axes = plt.subplots(1, n + 1, figsize=(2.2 * (n + 1), 2.6))
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(org.permute(1, 2, 0).numpy())
    axes[0].set_title(f"original\n(label={label0})", fontsize=9)

    for k, name in enumerate(names):
        img_adv, image, _ = advs_map[name][eps][idx]
        adv = (img_adv * std_c + mean_c).clamp(0, 1)[0]
        own = (image * std_c + mean_c).clamp(0, 1)[0]
        d = adv - own
        L2v = d.norm().item()

        disp = (0.5 + amp * d).clamp(0, 1)
        axes[k + 1].imshow(disp.permute(1, 2, 0).numpy())
        axes[k + 1].set_title(f"{name}\nL2={L2v:.3f} (x{amp:g})", fontsize=8)
    plt.tight_layout()
    plt.show()


def show_adv_images(advs_map, eps, idx, variants=None):
    mean_c, std_c = mean.cpu(), std.cpu()

    if variants is None:
        variants = list(advs_map.keys())
    else:
        variants = [v for v in variants if v in advs_map]
        if not variants:
            print("No valid variant name; check the keys of advs_map.")
            return

    first_key = variants[0]
    _, image0, label0 = advs_map[first_key][eps][idx]
    org = (image0 * std_c + mean_c).clamp(0, 1)[0]

    n_variants = len(variants)
    _, axes = plt.subplots(1, n_variants + 1, figsize=(2.2 * (n_variants + 1), 2.6))
    for ax in axes:
        ax.axis("off")

    axes[0].imshow(org.permute(1, 2, 0).numpy())
    axes[0].set_title(f"original\n(label={label0})", fontsize=9)

    for k, name in enumerate(variants):
        img_adv, image, _ = advs_map[name][eps][idx]
        adv = (img_adv * std_c + mean_c).clamp(0, 1)[0]
        own = (image * std_c + mean_c).clamp(0, 1)[0]
        L2v = (adv - own).norm().item()
        axes[k + 1].imshow(adv.permute(1, 2, 0).numpy())
        axes[k + 1].set_title(f"{name}\nL2={L2v:.3f}", fontsize=8)

    plt.tight_layout()
    plt.show()


def show_noise_injection(model, subset, sigma=0.05, n=5, seed=0):
    model.eval()
    torch.manual_seed(seed)
    xs = torch.stack([subset[i][0] for i in range(n)]).to(device)

    with torch.no_grad():
        pred_clean = model(xs).argmax(1)
        noisy = clip_valid(xs + torch.randn_like(xs) * sigma)
        pred_noisy = model(noisy).argmax(1)

    def to_img(t):
        img = (t * std[0] + mean[0]).clamp(0, 1).cpu().permute(1, 2, 0).numpy()
        return img

    _, axes = plt.subplots(2, n, figsize=(2 * n, 4.2))
    for k in range(n):
        for row, (img, pred) in enumerate(
            [(xs[k], pred_clean[k]), (noisy[k], pred_noisy[k])]
        ):
            ax = axes[row, k]
            ax.imshow(to_img(img))
            ax.set_title(f"pred {pred.item()}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("clean images", fontsize=10)
    axes[1, 0].set_ylabel("inject noise", fontsize=10)
    plt.tight_layout()
    plt.show()


def plot_defense_matrix(defenses, title="Defense comparison"):
    names = list(defenses.keys())
    clean = [defenses[n]["clean_acc"] * 100 for n in names]
    asrs = [defenses[n]["ASR"] * 100 for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(names, clean)
    axes[0].set_title("Clean accuracy")
    axes[0].set_ylabel("%")
    axes[1].bar(names, asrs)
    axes[1].set_title("Attack success rate (SimBA)")
    axes[1].set_ylabel("ASR (%)")

    # value labels
    for ax, vals in zip(axes, [clean, asrs]):
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def show_patch_correct(model, subset, patch, n_show=5, seed=123, **eot):
    torch.manual_seed(seed)
    X, Y = load_subset(subset)
    x_pixel = (X * std + mean).clamp(0, 1)
    x_patch = apply_patch(x_pixel, patch, **eot)
    with torch.no_grad():
        pred = model((x_patch - mean) / std).argmax(1)

    sel = (pred == Y).nonzero(as_tuple=True)[0]
    idx = sel[torch.randperm(sel.shape[0])[:n_show]]
    y, pr, xp = Y[idx], pred[idx], x_patch[idx]

    _, axes = plt.subplots(1, len(idx), figsize=(2 * len(idx), 2.4))
    for k, ax in enumerate(axes):
        ax.imshow(xp[k].detach().cpu().permute(1, 2, 0).numpy())
        ax.set_title(f"true={y[k].item()}\npred={pr[k].item()}", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def plot_training_curves(resnet_hist, cnn_hist):
    _, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.5))
    ep_r = range(1, len(resnet_hist["train_loss"]) + 1)
    ep_c = range(1, len(cnn_hist["train_loss"]) + 1)

    # loss
    ax_loss.plot(
        ep_r, resnet_hist["train_loss"], "--", color="C0", label="ResNet train"
    )
    ax_loss.plot(ep_r, resnet_hist["val_loss"], "-", color="C0", label="ResNet val")
    ax_loss.plot(ep_c, cnn_hist["train_loss"], "--", color="C1", label="CNN train")
    ax_loss.plot(ep_c, cnn_hist["val_loss"], "-", color="C1", label="CNN val")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("loss")
    ax_loss.legend()

    # accuracy
    ax_acc.plot(ep_r, resnet_hist["train_acc"], "--", color="C0", label="ResNet train")
    ax_acc.plot(ep_r, resnet_hist["val_acc"], "-", color="C0", label="ResNet val")
    ax_acc.plot(ep_c, cnn_hist["train_acc"], "--", color="C1", label="CNN train")
    ax_acc.plot(ep_c, cnn_hist["val_acc"], "-", color="C1", label="CNN val")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_title("accuracy")
    ax_acc.legend()

    plt.tight_layout()
    plt.show()
