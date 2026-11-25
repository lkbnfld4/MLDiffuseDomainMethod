import json
import random
from pathlib import Path

import numpy as np
import torch

from .losses import evaluate


def set_seed(seed):
    """Python, NumPy, and PyTorch RNG seed"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        loss_fn,
        h,
        epsilon,
        lr=1e-3,
        weight_decay=1e-4,
        epochs=100,
        grad_clip=1.0,
        run_dir="results",
        device=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        # self.model = torch.compile(self.model) # gpu not supported
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.h = h
        self.epsilon = epsilon
        self.epochs = epochs
        self.grad_clip = grad_clip
        self.run_dir = Path(run_dir)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=1e-8
        )

    def train_epoch(self):
        """train_loader full pass, return mean training loss."""
        total_loss = 0.0
        n_samples = 0

        self.model.train()
        for x, u, phi in self.train_loader:
            x = x.to(self.device)
            u = u.to(self.device)
            phi = phi.to(self.device)

            pred = self.model(x)
            loss = self.loss_fn(pred, u, phi, self.h)

            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            batch_size = x.size(0)
            total_loss += loss.item() * batch_size
            n_samples += batch_size

        return total_loss / n_samples

    def val_epoch(self):
        """return mean metrics val_loader"""
        rel_l2 = []
        rel_h1 = []
        bnd_l2 = []

        self.model.eval()
        with torch.no_grad():
            for x, u, phi in self.val_loader:
                x = x.to(self.device)
                u = u.to(self.device)
                phi = phi.to(self.device)

                pred = self.model(x)

                metrics = evaluate(pred, u, phi, self.h, self.epsilon)
                rel_l2.append(metrics["rel_l2"])
                rel_h1.append(metrics["rel_h1"])
                bnd_l2.append(metrics["bnd_l2"])

        rel_l2 = torch.cat(rel_l2)
        rel_h1 = torch.cat(rel_h1)
        bnd_l2 = torch.cat(bnd_l2)

        return {
            "rel_l2": rel_l2.mean().item(),
            "rel_h1": rel_h1.mean().item(),
            "bnd_l2": bnd_l2.mean().item(),
        }

    def save(self, path, epoch, val_metrics):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "val_metrics": val_metrics,
            },
            path,
        )

    def fit(self, log_interval=10):
        """training run and checkpoint"""
        history = []
        best_val = float("inf")

        self.run_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch()
            val_metrics = self.val_epoch()

            self.scheduler.step()

            lr_now = self.optimizer.param_groups[0]["lr"]
            record = {
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": train_loss,
                **val_metrics,
            }
            history.append(record)

            if val_metrics["rel_l2"] < best_val:
                best_val = val_metrics["rel_l2"]
                if self.run_dir is not None:
                    self.save(self.run_dir / "best.pt", epoch, val_metrics)

            if epoch % log_interval == 0:
                print(
                    f"epoch {epoch}/{self.epochs}",
                    f"lr={lr_now:.2e}",
                    f"train_loss={train_loss:.3e}",
                    f"val_l2={val_metrics['rel_l2']:.3e}",
                    f"val_h1={val_metrics['rel_h1']:.3e}",
                    flush=True,
                )

        with (self.run_dir / "history.json").open("w") as f:
            json.dump(history, f)

        return history
