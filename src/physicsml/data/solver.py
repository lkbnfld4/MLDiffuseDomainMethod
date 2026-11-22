import numpy as np
from ddfem.boundary import BndFlux_v, BndValue
from ddfem.geometry.domain_dune import DomainDune
from ddfem.model2ufl import model2ufl
from ddfem.transformers import Mix0DDM
from dune.fem.scheme import galerkin
from dune.fem.space import lagrange
from dune.ufl import Constant, DirichletBC
from ufl import SpatialCoordinate, as_vector

from .geometry import MultiBall


class ThermalDDMSolver:
    """ddfem solver for parametric circular diffuse-domain geometries.

    Omega = [-1, 1]^2 \\ union(circles)

    -Delta u + c * u = f in Omega
                   u = 0 on dOmega_obstacles
         du/dn + a*u = 0 on outer box walls
    """

    def __init__(
        self,
        grid_size,
        num_balls,
        epsilon_factor,
        cooling_rate,
        alpha,
        source_value,
        lower,
        upper,
    ):
        if grid_size < 4:
            raise ValueError(f"grid_size must be >= 4, got {grid_size}.")

        self.grid_size = grid_size
        self.cells = grid_size - 1
        self.num_balls = num_balls
        self.lower = lower
        self.upper = upper
        self.h = (upper[0] - lower[0]) / self.cells
        self.epsilon = epsilon_factor * self.h

        self.omega = MultiBall(
            num_balls=num_balls,
            epsilon=self.epsilon,
            name="obstacles",
        )

        self.domain = DomainDune(
            self.omega,
            [lower, upper, [self.cells, self.cells]],
        )
        self.space = lagrange(self.domain.gridView, order=1, dimRange=1)

        thermal_model = self._build_model(
            cooling_rate=cooling_rate,
            alpha=alpha,
            source_value=source_value,
            obstacle_boundary_name=self.omega.name,
        )

        self.model = Mix0DDM(thermal_model, self.domain, EXTRA_BOUNDARY=False)
        self.solution = self.space.function(name="u_h")

        form = model2ufl(self.model, self.solution.space, DirichletBC=DirichletBC)
        self._scheme = galerkin(form, solver=("suitesparse", "umfpack"))

        self.coordinates = self._build_coordinates()

    @staticmethod
    def _build_model(cooling_rate, alpha, source_value, obstacle_boundary_name):
        """isolated model class for own UFL Constants."""
        c = Constant(cooling_rate, name="cooling")
        a = Constant(alpha, name="alpha")
        s = Constant(source_value, name="source")

        class ThermalModel:
            cooling_rate = c
            alpha = a
            source = s

            @staticmethod
            def S_i(t, x, U, DU):
                return -ThermalModel.cooling_rate * U + as_vector([ThermalModel.source])

            @staticmethod
            def F_v(t, x, U, DU):
                return DU

            robin_flux = BndFlux_v(lambda t, x, U, DU, n: -ThermalModel.alpha * U)
            boundary = {  # noqa: RUF012
                obstacle_boundary_name: BndValue(as_vector([0])),
                **dict.fromkeys(range(1, 5), robin_flux),
            }

        return ThermalModel

    def _build_coordinates(self):
        x = SpatialCoordinate(self.space)

        self.solution.interpolate(as_vector([x[0]]))
        dof_x = self.solution.as_numpy.copy()
        self.solution.interpolate(as_vector([x[1]]))
        dof_y = self.solution.as_numpy.copy()

        self.solution.clear()

        return np.column_stack([dof_x, dof_y])

    def solve(self, spec):
        self.omega.update(spec)
        self._scheme.solve(target=self.solution)
        return self.solution

    def solve_numpy(self, spec):
        fields = {"u": self.solve(spec).as_numpy.copy()}

        # self.solution.interpolate(self.domain.fullSDF)
        # fields["sdf"] = self.solution.as_numpy.copy()
        self.domain.phi([0, 0])  # only generates if check value
        self.solution.interpolate(self.domain._phi)
        fields["phi"] = self.solution.as_numpy.copy()
        self.solution.clear()

        return fields
