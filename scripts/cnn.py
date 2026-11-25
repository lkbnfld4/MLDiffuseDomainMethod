from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from physicsml.data.dataset import ThermalDataset
from physicsml.training.losses import evaluate, relative_l2
from physicsml.training.trainer import Trainer, set_seed

set_seed(1)

h5_path = Path("data/thermal_ddm.h5")
batch_size = 256
epochs = 300
run_dir = Path("results/cnn")

train_ds = ThermalDataset(h5_path, "train")
val_ds = ThermalDataset(h5_path, "val")

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)


print(f"Train: {len(train_ds)}  Valid: {len(val_ds)}")
print(f"Train Batches: {len(train_loader)}  Valid Batches: {len(val_loader)}")


def conv_block(in_c, out_c, padding=None, dilation=1):
    if padding is None:
        # padding = dilation * (kernel_size - 1) // 2
        padding = dilation
    return nn.Sequential(
        nn.Conv2d(
            in_c, out_c, kernel_size=3, padding=padding, dilation=dilation, bias=False
        ),
        nn.BatchNorm2d(out_c),
        nn.GELU(),
    )


# coprimes
model = nn.Sequential(
    conv_block(3, 32, dilation=1),
    conv_block(32, 32, dilation=2),
    conv_block(32, 32, dilation=5),
    conv_block(32, 32, dilation=7),
    conv_block(32, 32, dilation=11),
    conv_block(32, 32, dilation=13),
    nn.Conv2d(32, 1, kernel_size=1),
)
print(f"parameters: {sum(p.numel() for p in model.parameters())}")


def loss_fn(pred, u, phi, h):
    return relative_l2(pred, u, (phi >= 0.5).float())


trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=loss_fn,
    h=train_ds.h,
    epsilon=train_ds.epsilon,
    lr=2e-3,
    weight_decay=1e-4,
    epochs=epochs,
    run_dir=run_dir,
)
history = trainer.fit(log_interval=10)

# Load best validation checkpoint and test on ID (1 ball) and OOD (2 & 3 balls)
ckpt = torch.load(run_dir / "best.pt", map_location=trainer.device, weights_only=True)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"loaded {ckpt['epoch']}: val_l2={ckpt['val_metrics']['rel_l2']:.3e}")

for split in ("test_id", "test_ood_2", "test_ood_3"):
    ds = ThermalDataset(h5_path, split)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    rel_l2, rel_h1, bnd_l2 = [], [], []

    with torch.no_grad():
        for x, u, phi in loader:
            pred = model(x.to(trainer.device))
            m = evaluate(
                pred, u.to(trainer.device), phi.to(trainer.device), ds.h, ds.epsilon
            )
            rel_l2.append(m["rel_l2"].cpu())
            rel_h1.append(m["rel_h1"].cpu())
            bnd_l2.append(m["bnd_l2"].cpu())

    rel_l2 = torch.cat(rel_l2)
    rel_h1 = torch.cat(rel_h1)
    bnd_l2 = torch.cat(bnd_l2)

    print(
        f"{split}:",
        f"rel_l2={rel_l2.mean():.3e} (p95={torch.quantile(rel_l2, 0.95):.2e})",
        f"rel_h1={rel_h1.mean():.3e}",
        f"bnd_l2={bnd_l2.mean():.3e}",
    )

# plot loss
fig, axes = plt.subplots(1, 3, figsize=(10, 3))

ep = [r["epoch"] for r in history]
train_loss = [r["train_loss"] for r in history]
val_loss = [r["rel_l2"] for r in history]
axes[0].plot(ep, train_loss, label="train L2")
axes[0].plot(ep, val_loss, label="val L2")
axes[0].set_yscale("log")
axes[0].set_xlabel("epoch")
axes[0].set_title("loss")
axes[0].legend()

# plot example
test_id = ThermalDataset(h5_path, "test_id")
x0, u0, _ = test_id[0]
with torch.no_grad():
    p0 = model(x0.unsqueeze(0).to(trainer.device)).cpu()[0, 0]

X = x0[1].numpy()
Y = x0[2].numpy()

im = axes[1].pcolormesh(X, Y, u0[0].numpy())
axes[1].set_aspect("equal")
axes[1].set_title("Data u")
fig.colorbar(im, ax=axes[1])

im = axes[2].pcolormesh(X, Y, p0.numpy())
axes[2].set_aspect("equal")
axes[2].set_title("Predicted u")
fig.colorbar(im, ax=axes[2])

fig.savefig(run_dir / "summary.png", dpi=150)
plt.close(fig)
