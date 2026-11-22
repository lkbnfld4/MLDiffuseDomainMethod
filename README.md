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
