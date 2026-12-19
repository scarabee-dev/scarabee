from .._scarabee.geo import (
    Vertex,
    Segment,
    Arc,
    Circle,
    Wire,
    Face,
    BoundingBox,
    SourceRegion,
    SVGStyle,
    SVGExporter,
)
from .._scarabee import CrossSection
from .carcell import carcell
from .symmetry import Symmetry
from .source_region_color_selector import SourceRegionColorSelector


class SRCollection:
    """
    A collection of SoureRegion instances that are meant to be placed and
    translated together in a geometry.

    An SRCollection object supports the += and -= operators to translate all
    contained SoureRegions in a uniform manner according to a Vertex.

    Attributes
    ----------
    source_regions : list[SoureRegion]
        List of SourceRegion instances.
    """

    def __init__(self, source_regions: list[SourceRegion]):
        """
        Creates a source region collection from a list of SoureRegion instances.

        Parameters
        ----------
        source_regions : list[SoureRegion]
            List of SourceRegion instances.
        """
        self.source_regions = source_regions
        if len(self.source_regions) == 0:
            raise RuntimeError("A SRCollection must have at least one SourceRegion.")
        self.bounding_box: BoundingBox = self.source_regions[0].face.bounding_box
        self._update_bounding_box()

    def _update_bounding_box(self):
        self.bounding_box: BoundingBox = self.source_regions[0].face.bounding_box
        for i in range(len(self.source_regions)):
            self.bounding_box.expand(self.source_regions[i].face.bounding_box)

    def __iadd__(self, t: Vertex):
        for sr in self.source_regions:
            sr.face.translate(t)
        self._update_bounding_box
        return self

    def __isub__(self, t: Vertex):
        for sr in self.source_regions:
            sr.face.translate(-t)
        self._update_bounding_box
        return self

    def append(self, sr: SourceRegion) -> None:
        """
        Adds a new SourceRegion to the collection.

        This method automatically updates the bounding_box attribute.

        Parameters
        ----------
        sr : SourceRegion
            Source region to add to the collection.
        """
        self.source_regions.append(sr)
        self._update_bounding_box()

    def add_to_svg(
        self, svg: SVGExporter, color_selector: SourceRegionColorSelector
    ) -> None:
        """
        Adds all contained SoureRegion instances to the SVG plot.

        Parameters
        ----------
        svg : SVGExporter
            The SVG plot where the SoureRegions are added.
        color_selector : SourceRegionColorSelector
            The color selector to determine how each SoureRegion is colored.
        """
        style = svg.default_style
        for sr in self.source_regions:
            style.fill = color_selector(sr)
            svg.add_component(sr.face, style)


class CartesianCell(SRCollection):
    def __init__(self, source_regions: list[SourceRegion], symmetry: Symmetry):
        super().__init__(source_regions)
        self.symmetry = symmetry

    @property
    def x_low(self) -> float:
        return self.bounding_box.low.x

    @property
    def x_high(self) -> float:
        return self.bounding_box.high.x

    @property
    def y_low(self) -> float:
        return self.bounding_box.low.y

    @property
    def y_high(self) -> float:
        return self.bounding_box.high.y

    @property
    def dx(self) -> float:
        return self.x_high - self.x_low

    @property
    def dy(self) -> float:
        return self.y_high - self.y_low


class HomogCarCell(CartesianCell):
    def __init__(self, lx: float, ly: float, xs: CrossSection, nx: int, ny: int):
        self.lx = lx
        self.ly = ly
        self.nx = nx
        self.ny = ny
        self.xs = xs

        if self.lx <= 0.0:
            raise ValueError("lx must be > 0.")
        if self.ly <= 0.0:
            raise ValueError("ly must be > 0.")
        if self.nx <= 0:
            raise ValueError("nx must be > 0")
        if self.ny <= 0:
            raise ValueError("ny must be > 0")

        delt_x = Vertex(self.lx / self.nx, 0.0)
        delt_y = Vertex(0.0, self.ly / self.ny)

        sr_list: list[SourceRegion] = []

        y_min = -0.5 * self.ly
        for j in range(self.ny):
            x_min = -0.5 * self.lx
            for i in range(self.nx):
                III = Vertex(x_min, y_min)
                IV = III + delt_x
                I = IV + delt_y
                II = I - delt_x

                face = Face(
                    Wire(
                        [
                            Segment(I, II),
                            Segment(II, III),
                            Segment(III, IV),
                            Segment(IV, I),
                        ]
                    )
                )
                sr_list.append(SourceRegion(face, xs))

                x_min += delt_x.x
            y_min += delt_y.y

        super().__init__(sr_list, Symmetry.FULL)


class PWRCell(CartesianCell):
    def __init__(
        self,
        pitch: float,
        radii: list[float],
        xs: list[CrossSection],
        isect: int = 4,
        jsect: int = 0,
    ):
        self.pitch = pitch
        self.radii = radii
        self.xs = xs
        self.isect = isect
        self.jsect = jsect

        if self.pitch <= 0.0:
            raise ValueError("pitch must be > 0.")

        if len(self.xs) != len(self.radii) + 1:
            raise RuntimeError(
                "xs list must have one more entry than the number of radii."
            )

        if self.isect not in [-1, 0, 1, 2, 3, 4]:
            raise ValueError("isect must be one of [-1, 0, 1, 2, 3, 4].")

        if self.jsect < 0 or self.jsect > len(self.radii):
            raise ValueError("jsect must be in the interval [0, len(radii)].")

        # Dict to convert from isect to number of angular regions
        num_ang_segs = {-1: 4, 0: 1, 1: 4, 2: 8, 3: 8, 4: 8}

        # Get all our regions
        faces = carcell(self.pitch, self.pitch, self.radii, self.isect, self.jsect)

        # Build all the source regions
        sr_list: list[SourceRegion] = []

        xs_ind = 0
        ring_ind = 0
        ang_ind = 0
        for face in faces:
            sr_list.append(SourceRegion(face, xs[xs_ind]))

            if ring_ind < self.jsect:
                # No angular segments !
                xs_ind += 1
                ring_ind += 1
            else:
                # Angular segments
                ang_ind += 1

                if ang_ind == num_ang_segs[self.isect]:
                    ang_ind = 0
                    xs_ind += 1
                    ring_ind += 1
                    if xs_ind == len(self.xs):
                        xs_ind = -1

        super().__init__(sr_list, Symmetry.FULL)
