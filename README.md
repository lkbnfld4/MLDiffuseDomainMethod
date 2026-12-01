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

A dilated CNN and a 4-level U-Net2d.

Trained on geometry:
- 1 ball
- [1, 2] balls

Tested on:
- 1 ball (`test_id`),
- 2 ball (`test_ood_2`)
- unseen 3 ball (`test_ood_3`).

## Results

![Unseen 3 ball comparison](assets/ood3_comparison.png)

| Model | Params | Split | rel_l2 | rel_l2 (p95) | rel_h1 | bnd_l2 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| CNN 1 | 47,361 | test_id | 0.0061 | 0.0105 | 0.0952 | 0.0588 |
| CNN 1 | 47,361 | test_ood_2 | 0.0510 | 0.0767 | 0.2007 | 0.3578 |
| CNN 1 | 47,361 | test_ood_3 | 0.0800 | 0.1060 | 0.2853 | 0.4849 |
| UNet 1 | 450,481 | test_id | 0.0030 | 0.0045 | 0.0479 | 0.0400 |
| UNet 1 | 450,481 | test_ood_2 | 0.0951 | 0.1363 | 0.2190 | 0.3195 |
| UNet 1 | 450,481 | test_ood_3 | 0.1737 | 0.2406 | 0.3560 | 0.5218 |
| CNN [1, 2] | 47,361 | test_id | 0.0063 | 0.0111 | 0.0844 | 0.0470 |
| CNN [1, 2] | 47,361 | test_ood_2 | 0.0113 | 0.0221 | 0.1040 | 0.0674 |
| CNN [1, 2] | 47,361 | test_ood_3 | 0.0177 | 0.0298 | 0.1316 | 0.1131 |
| UNet [1, 2] | 450,481 | test_id | 0.0022 | 0.0032 | 0.0319 | 0.0250 |
| UNet [1, 2] | 450,481 | test_ood_2 | 0.0035 | 0.0052 | 0.0343 | 0.0298 |
| UNet [1, 2] | 450,481 | test_ood_3 | 0.0071 | 0.0112 | 0.0422 | 0.0458 |

![Benchmark bar chart](assets/benchmark_bars.png)

### Takeaways

**1 ball training misses hole-to-hole cooling**

U-Net beats CNN in-distribution,
but over-specializes to single holes
and fails between holes out of distribution.

**2 ball training unlocks 3 ball generalization**

Adding 2 ball samples drops U-Net's error on unseen 3 ball,
though U-Net has ~10x more parameters than the CNN.

**Worst 3 ball case `#103`** `rel_l2 = 0.0169`

Error increases with hole spacing.
Widely separated holes differ most from 2 ball domains, plus a corner error likely from `Conv2d` padding.

![Worst-case 3 ball analysis](assets/worst_case_ood3.png)

## Running It

```bash
uv run python scripts/generate_data.py --config <config>
uv run python scripts/train.py --model <model> --train-splits <split> --val-splits <split>
uv run python scripts/evaluate.py
```

## References

- Vincent Dumoulin1F and Francesco Visi (2018)
    "A guide to convolution arithmetic for deep learning"
    [arXiv:1603.07285](https://arxiv.org/abs/1603.07285)
- Olaf Ronneberger, Philipp Fischer, and Thomas Brox (2015).
    "U-Net: Convolutional Networks for Biomedical Image Segmentation"
    [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- [ultralytics - A guide on U-Net architecture and its applications](https://www.ultralytics.com/blog/a-guide-on-u-net-architecture-and-its-applications)
