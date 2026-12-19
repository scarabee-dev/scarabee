from .._scarabee.geo import (
    Vertex,
    Segment,
    Arc,
    Circle,
    Wire,
    Face,
    BoundingBox,
    SourceRegion,
) 
from .._scarabee import CrossSection
from .source_region_collections import SRCollection, CartesianCell
from .rect_lattice import RectLattice
from .symmetry import Symmetry

def ensleeve(tile: CartesianCell | RectLattice, width: float, max_length: float, xs: CrossSection, symmetry: Symmetry) -> None:
    pass
