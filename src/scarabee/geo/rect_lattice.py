from __future__ import annotations

from .._scarabee.geo import Vertex, SourceRegion
from .source_region_collections import SRCollection, CartesianCell


class RectLattice:
    def __init__(self, dx: list[float], dy: list[float]):
        self.dx = list(dx)
        self.dy = list(dy)

        for ddx in self.dx:
            if ddx <= 0.0:
                raise ValueError("All dx values must be > 0.")

        for ddy in self.dy:
            if ddy <= 0.0:
                raise ValueError("All dy values must be > 0.")

        self._cells: list[list[CartesianCell | RectLattice | None]] = [
            [None for _ in range(self.nx)] for _ in range(self.ny)
        ]

    @property
    def nx(self) -> int:
        return len(self.dx)

    @property
    def ny(self) -> int:
        return len(self.dy)

    def _no_nones(self) -> bool:
        for j in range(len(self.cells)):
            for i in range(len(self.cells[j])):
                if self.cells[j][i] is None:
                    return False
        return True

    @property
    def cells(self) -> list[list[CartesianCell | RectLattice | None]]:
        return self._cells

    @cells.setter
    def cells(self, cells: list[list[CartesianCell | RectLattice | None]]) -> None:
        if len(cells) != self.ny:
            raise ValueError("cells must have a length of ny")
        for j in range(len(cells)):
            if len(cells[j]) != self.nx:
                raise ValueError(f"cells[{j}] must have a length of nx")

        for j in range(len(cells)):
            dy = self.dy[j]
            for i in range(len(cells[j])):
                dx = self.dx[i]

                # Swap y direction so "what you see is what you get"
                self._cells[j][i] = cells[-(j + 1)][i]

                # Make sure that the widths are in agreement
                if self._cells[j][i] is not None:
                    cell = self._cells[j][i]
                    cell_dx = dx
                    cell_dy = dy
                    if isinstance(cell, RectLattice):
                        cell_dx = sum(cell.dx)
                        cell_dy = sum(cell.dy)
                    elif isinstance(cell, CartesianCell):
                        cell_dx = cell.dx
                        cell_dy = cell.dy

                    if abs(cell_dx - dx) > 1.E-12:
                        raise ValueError(f"Cell at index ({-(j+1)}, {i}) has an x-width of {cell_dx}, but lattice has an expected width of {dx}.")
                    elif abs(cell_dy - dy) > 1.E-12:
                        raise ValueError(f"Cell at index ({-(j+1)}, {i}) has a y-width of {cell_dy}, but lattice has an expected width of {dy}.")

    def flatten(self) -> SRCollection:
        """
        if not self._no_nones():
            raise RuntimeError("Cannot have None in lattice when flattening.")
        """

        flattened_srs: list[SourceRegion] = []

        Dx = sum(self.dx)
        Dy = sum(self.dy)

        j = 0
        ty = -0.5 * Dy + 0.5 * self.dy[j]
        for cell_y_row in self.cells:
            i = 0
            tx = -0.5 * Dy + 0.5 * self.dx[i]
            for cell in cell_y_row:
                # assert cell is not None # Checked at beginning of method
                t = Vertex(tx, ty)
                if cell is None:
                    pass
                if isinstance(cell, SRCollection):
                    for sr in cell.source_regions:
                        new_sr = sr.clone()
                        assert new_sr is not None
                        flattened_srs.append(new_sr)
                        flattened_srs[-1] += t
                        assert flattened_srs[-1] is not None
                elif isinstance(cell, RectLattice):
                    src = cell.flatten()
                    src += t
                    flattened_srs += src.source_regions

                tx += 0.5 * self.dx[i]
                i += 1
                if i < self.nx:
                    tx += 0.5 * self.dx[i]

            ty += 0.5 * self.dy[j]
            j += 1
            if j < self.ny:
                ty += 0.5 * self.dy[j]

        return SRCollection(flattened_srs)
