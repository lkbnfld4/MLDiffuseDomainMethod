from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from physicsml.data.dataset import ThermalDataset
from physicsml.models import DilatedCNN, UNet2d
from physicsml.training.losses import evaluate

h5_path = Path("data/thermal_ddm.h5")
assets_dir = Path("assets")
assets_dir.mkdir(parents=True, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 128

checkpoints = [
    ("CNN 1", "cnn", Path("results/cnn1ball/best.pt")),
    ("UNet 1", "unet", Path("results/unet1ball/best.pt")),
    ("CNN [1, 2]", "cnn", Path("results/cnnmultiball/best.pt")),
    ("UNet [1, 2]", "unet", Path("results/unetmultiball/best.pt")),
]
splits = ("test_id", "test_ood_2", "test_ood_3")
split_labels = {
    "test_id": "1 ball",
    "test_ood_2": "2 balls",
    "test_ood_3": "3 balls",
}


def load_model(kind, ckpt_path):
    model = DilatedCNN(channels=32) if kind == "cnn" else UNet2d(base_channels=16)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def eval_model_on_split(model, ds):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    preds, rel_l2, rel_h1, bnd_l2 = [], [], [], []
    with torch.no_grad():
        for x, u, phi in loader:
            pred = model(x.to(device))
            m = evaluate(pred, u.to(device), phi.to(device), ds.h, ds.epsilon)
            preds.append(pred.cpu())
            rel_l2.append(m["rel_l2"].cpu())
            rel_h1.append(m["rel_h1"].cpu())
            bnd_l2.append(m["bnd_l2"].cpu())
    return {
        "pred": torch.cat(preds, dim=0),
        "rel_l2": torch.cat(rel_l2),
        "rel_h1": torch.cat(rel_h1),
        "bnd_l2": torch.cat(bnd_l2),
    }


def min_hole_dist(params):
    dists = np.empty(len(params), dtype=np.float32)
    for i, circles in enumerate(params):
        shortest = np.inf
        for a in range(len(circles)):
            for b in range(a + 1, len(circles)):
                center_dist = np.hypot(
                    circles[a, 0] - circles[b, 0], circles[a, 1] - circles[b, 1]
                )
                dist = center_dist - circles[a, 2] - circles[b, 2]
                shortest = min(shortest, dist)
        dists[i] = shortest
    return dists


datasets = {s: ThermalDataset(h5_path, s) for s in splits}
models = {}
param_counts = {}
results = {}

for label, kind, ckpt_path in checkpoints:
    model = load_model(kind, ckpt_path)
    models[label] = model
    param_counts[label] = sum(p.numel() for p in model.parameters())
    results[label] = {s: eval_model_on_split(model, datasets[s]) for s in splits}

# markdown benchmark
print("| Model | Params | Split | rel_l2 | rel_l2 (p95) | rel_h1 | bnd_l2 |")
print("| :--- | ---: | :--- | ---: | ---: | ---: | ---: |")
for label, _, _ in checkpoints:
    for s in splits:
        r = results[label][s]
        print(
            f"| {label} | {param_counts[label]:,} | {s} | "
            f"{r['rel_l2'].mean():.4f} | {torch.quantile(r['rel_l2'], 0.95):.4f} | "
            f"{r['rel_h1'].mean():.4f} | {r['bnd_l2'].mean():.4f} |"
        )

#  unseen 3 balls geometry (test_ood_3[0])
ds3 = datasets["test_ood_3"]
idx = 0
x0, u0, phi0 = ds3[idx]
X = x0[1].numpy()
Y = x0[2].numpy()
u_np = u0[0].numpy()
phi_np = phi0[0].numpy()
vmin, vmax = u_np.min(), u_np.max()

compare_models = ["UNet 1", "CNN [1, 2]", "UNet [1, 2]"]
fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)

im = axes[0, 0].pcolormesh(X, Y, u_np, vmin=vmin, vmax=vmax)
axes[0, 0].set_aspect("equal")
axes[0, 0].set_title("$u$")
fig.colorbar(im, ax=axes[0, 0], fraction=0.046, pad=0.04)

im = axes[1, 0].pcolormesh(X, Y, phi_np, cmap="coolwarm", vmin=0.0, vmax=1.0)
axes[1, 0].set_aspect("equal")
axes[1, 0].set_title("Phase Field $\\phi$")
fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04)

for col, label in enumerate(compare_models, start=1):
    r = results[label]["test_ood_3"]
    pred_np = r["pred"][idx, 0].numpy()
    err_np = np.abs(pred_np - u_np)
    l2_val = float(r["rel_l2"][idx])

    im = axes[0, col].pcolormesh(X, Y, pred_np, vmin=vmin, vmax=vmax)
    axes[0, col].set_aspect("equal")
    axes[0, col].set_title(f"{label}")
    fig.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.04)

    im = axes[1, col].pcolormesh(X, Y, err_np, shading="auto")
    axes[1, col].set_aspect("equal")
    axes[1, col].set_title("$|$Error$|$")
    fig.colorbar(im, ax=axes[1, col], fraction=0.046, pad=0.04)

fig.savefig(assets_dir / "ood3_comparison.png", dpi=150)
plt.close(fig)

# bar chart comparing all 4 results across splits and metrics
metrics_info = [
    ("rel_l2", "$L^2$"),
    ("rel_h1", "$H^1$"),
    ("bnd_l2", "Boundary $L^2$"),
]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
x_pos = np.arange(len(splits))
width = 0.19

for ax, (metric, title) in zip(axes, metrics_info):
    for i, (label, _, _) in enumerate(checkpoints):
        vals = [float(results[label][s][metric].mean()) for s in splits]
        offset = (i - 1.5) * width
        ax.bar(x_pos + offset, vals, width=width, label=label)
    ax.set_yscale("log")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([split_labels[s] for s in splits], fontsize=9)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

axes[0].set_ylabel("Relative error")
axes[0].legend(fontsize=8)
fig.savefig(assets_dir / "benchmark_bars.png", dpi=150)
plt.close(fig)

# worst-case for best model (UNet [1, 2]) on unseen 3 balls ood
best_label = "UNet [1, 2]"
r3 = results[best_label]["test_ood_3"]
worst_idx = int(torch.argmax(r3["rel_l2"]))
xw, uw, _ = ds3[worst_idx]
Xw, Yw = xw[1].numpy(), xw[2].numpy()
uw_np = uw[0].numpy()
predw_np = r3["pred"][worst_idx, 0].numpy()
errw_np = np.abs(predw_np - uw_np)
wmin, wmax = uw_np.min(), uw_np.max()

with h5py.File(h5_path, "r") as f:
    ood3_params = f["test_ood_3"]["params"][:]
dists = min_hole_dist(ood3_params)
l2_all = r3["rel_l2"].numpy()

fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)

fig.suptitle(f"Worst 3 balls: {worst_idx}")
im = axes[0].pcolormesh(Xw, Yw, uw_np, vmin=wmin, vmax=wmax)
axes[0].set_aspect("equal")
axes[0].set_title("$u$")
fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

im = axes[1].pcolormesh(Xw, Yw, predw_np, vmin=wmin, vmax=wmax)
axes[1].set_aspect("equal")
axes[1].set_title(f"{best_label}")
fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

im = axes[2].pcolormesh(Xw, Yw, errw_np, shading="auto")
axes[2].set_aspect("equal")
axes[2].set_title("$|$Error$|$")
fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

axes[3].scatter(dists, l2_all, s=22, alpha=0.75)
axes[3].scatter(
    [dists[worst_idx]],
    [l2_all[worst_idx]],
    color="red",
    s=55,
    zorder=5,
    label=f"{worst_idx}",
)
axes[3].set_xlabel("Min hole distance")
axes[3].set_ylabel("Relative $L^2$")
axes[3].set_title("Error vs distance")
axes[3].grid(alpha=0.3)
axes[3].legend(fontsize=8)

fig.savefig(assets_dir / "worst_case_ood3.png", dpi=150)
plt.close(fig)

print(
    f"worst test_ood_3 sample for {best_label}: {worst_idx} "
    f"(rel_l2={l2_all[worst_idx]:.4f}, rel_h1={float(r3['rel_h1'][worst_idx]):.4f}, "
    f"min_dist={dists[worst_idx]:.3f})"
)
