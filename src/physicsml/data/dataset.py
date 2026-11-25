import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class ThermalDataset(Dataset):
    """loads HDF5 into image-like (C, H, W).

    Each sample returns (x, u, phi):
      - x:   (3, H, W) input channels [phi, X, Y] in [0, 1] and [-1, 1]
      - u:   (1, H, W) solution
      - phi: (1, H, W)  in [0, 1]
    """

    def __init__(self, h5_path, splits):
        if isinstance(splits, str):
            splits = [splits]

        x_list, u_list, phi_list = [], [], []
        self.h = None
        self.epsilon = None
        self.grid_size = None

        with h5py.File(h5_path, "r") as f:
            for name in splits:
                grp = f[name]

                g = int(grp.attrs["grid_size"])
                h = float(grp.attrs["h"])
                eps = float(grp.attrs["epsilon"])
                if self.grid_size is None:
                    self.grid_size = g
                    self.h = h
                    self.epsilon = eps
                elif g != self.grid_size:
                    raise ValueError(
                        f"Mixed grid sizes in one dataset: {self.grid_size} vs {g}"
                    )

                coords = grp["coordinates"][:]
                order = np.lexsort(coords.T)

                # reshape (N, g*g) DOFs onto (N, H, W) using saved coordinates
                u_grid = grp["u"][:][:, order].reshape(-1, g, g)
                phi_grid = grp["phi"][:][:, order].reshape(-1, g, g)
                # reshape (g*g, 2) coordinates into (g,g,2)
                xy_grid = coords[order].reshape(g, g, 2)

                # broadcast view of (X, Y) all N samples
                n = u_grid.shape[0]
                x = np.broadcast_to(xy_grid[:, :, 0], (n, g, g))
                y = np.broadcast_to(xy_grid[:, :, 1], (n, g, g))
                x_stacked = np.stack([phi_grid, x, y], axis=1)  # (N, C, H, W)

                x_list.append(torch.from_numpy(x_stacked))
                u_list.append(torch.from_numpy(u_grid[:, None, :, :]))
                phi_list.append(torch.from_numpy(phi_grid[:, None, :, :]))

        self.x = torch.cat(x_list, dim=0)
        self.u = torch.cat(u_list, dim=0)
        self.phi = torch.cat(phi_list, dim=0)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.u[idx], self.phi[idx]
