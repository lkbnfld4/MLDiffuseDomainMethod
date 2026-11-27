# PyTorch + Diffuse Domain Method for PDEs

Exploring PyTorch
using
[dune-fem](https://www.dune-project.org/modules/dune-fem/)
and
[ddfem](https://ddfem.readthedocs.io/en/latest/index.html).


The diffuse domain method embeds obstacles in the $[-1, 1]^2$ box
via a smooth phase field $\phi(x) \in [0, 1]$
into the PDE to allow an unfitted regular $64\times64$ grid.

PDE:
$$-\Delta u + 2u = 10 \quad \text{in } \Omega$$
with 
$u = 0$ on circular holes
and
$\partial_n u + u = 0$ on outer walls.

Models:
Trained to learn $[\phi, x, y] \mapsto u$.

## Running It

```bash
uv run python scripts/generate_data.py --config <config>
uv run python scripts/train.py --model <model> --train-splits <split> --val-splits <split>
```

## References

- Vincent Dumoulin1F and Francesco Visi (2018)
    "A guide to convolution arithmetic for deep learning"
    [arXiv:1603.07285](https://arxiv.org/abs/1603.07285)
- Olaf Ronneberger, Philipp Fischer, and Thomas Brox (2015).
    "U-Net: Convolutional Networks for Biomedical Image Segmentation"
    [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- [ultralytics - A guide on U-Net architecture and its applications](https://www.ultralytics.com/blog/a-guide-on-u-net-architecture-and-its-applications)
