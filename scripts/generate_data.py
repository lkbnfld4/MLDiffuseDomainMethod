import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml

from physicsml.data.geometry import sample_ball_geometries
from physicsml.data.solver import ThermalDDMSolver

parser = argparse.ArgumentParser(
    description="Generate Diffuse Domain dataset"
)
parser.add_argument(
    "--config", type=Path, default=Path("configs/data_thermal_quick.yaml")
)
args = parser.parse_args()

with args.config.open("r") as f:
    cfg = yaml.safe_load(f)

output_path = Path(cfg["output_path"])
output_path.parent.mkdir(parents=True, exist_ok=True)

base_grid = cfg["grid_size"]
lower = cfg["lower"]
upper = cfg["upper"]
base_num_balls = cfg["num_balls"]
base_seed = int(cfg["seed"])
pde_cfg = cfg["pde"]

with h5py.File(output_path, "w") as h5_file:
    h5_file.attrs["config_yaml"] = yaml.safe_dump(cfg)
    h5_file.attrs["base_grid_size"] = base_grid
    h5_file.attrs["seed"] = base_seed

    for split_idx, (split_name, split_cfg) in enumerate(cfg["splits"].items()):
        grid_size = int(split_cfg.get("grid_size", base_grid))
        num_balls = int(split_cfg.get("num_balls", base_num_balls))
        split_seed = base_seed + split_idx

        solver = ThermalDDMSolver(
            grid_size=grid_size,
            num_balls=num_balls,
            epsilon_factor=float(pde_cfg["epsilon_factor"]),
            cooling_rate=float(pde_cfg["cooling_rate"]),
            alpha=float(pde_cfg["alpha"]),
            source_value=float(pde_cfg["source_value"]),
            lower=lower,
            upper=upper,
        )

        specs = sample_ball_geometries(
            n_samples=int(split_cfg["n_samples"]),
            num_balls=num_balls,
            radius_range=tuple(split_cfg["radius_range"]),
            wall_margin=float(split_cfg.get("wall_margin", 0.14)),
            min_gap=float(split_cfg.get("min_gap", 0.08)),
            lower=lower,
            upper=upper,
            seed=split_seed,
        )

        n = len(specs)
        g = solver.grid_size

        u_arr = np.empty((n, g * g), dtype=np.float32)
        phi_arr = np.empty((n, g * g), dtype=np.float32)
        params_arr = np.empty((n, num_balls, 3), dtype=np.float32)
        for i, spec in enumerate(specs):
            res_np = solver.solve_numpy(spec)

            u_arr[i] = res_np["u"]
            phi_arr[i] = res_np["phi"]
            params_arr[i] = np.asarray(
                [(ob.center[0], ob.center[1], ob.radius) for ob in spec]
            )

            if (i + 1) % max(1, n // 5) == 0 or (i + 1) == n:
                print(f"[{split_name}] {i + 1:>4d}/{n}", flush=True)

        grp = h5_file.create_group(split_name)
        grp.create_dataset("u", data=u_arr, compression="gzip")
        grp.create_dataset("phi", data=phi_arr, compression="gzip")
        grp.create_dataset("coordinates", data=solver.coordinates.astype(np.float32))
        grp.create_dataset("params", data=params_arr)

        grp.attrs["grid_size"] = g
        grp.attrs["h"] = solver.h
        grp.attrs["epsilon"] = solver.epsilon
        grp.attrs["seed"] = split_seed

print(f"dataset: {output_path}")

gallery_path = Path(cfg["gallery_path"])
gallery_path.parent.mkdir(parents=True, exist_ok=True)

with h5py.File(output_path, "r") as f:
    splits = list(f.keys())[:3]

    fig, axes = plt.subplots(
        len(splits), 2, figsize=(8, 3.4 * len(splits)), constrained_layout=True
    )
    if len(splits) == 1:
        axes = axes[None, :]

    for row, split_name in enumerate(splits):
        grp = f[split_name]
        idx = 0
        coords = grp["coordinates"][:]
        x, y = coords[:, 0], coords[:, 1]
        phi = grp["phi"][idx]
        u = grp["u"][idx]

        im0 = axes[row, 0].tripcolor(x, y, phi, shading="gouraud", cmap="viridis")
        axes[row, 0].set_aspect("equal")
        axes[row, 0].set_title(f"{split_name} $\\phi$")
        fig.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.04)

        im1 = axes[row, 1].tripcolor(x, y, u, shading="gouraud", cmap="inferno")
        axes[row, 1].set_aspect("equal")
        axes[row, 1].set_title(f"{split_name} $u(x)$")
        fig.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)

    fig.savefig(gallery_path, dpi=150)
    plt.close(fig)
print(f"dataset gallery: {gallery_path}")
