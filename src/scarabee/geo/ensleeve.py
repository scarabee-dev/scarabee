from .._scarabee.geo import (
    Vertex,
    Segment,
    Wire,
    Face,
    BoundingBox,
    SourceRegion,
    face_union,
)
from .._scarabee import CrossSection
from .source_region_collections import SRCollection
from .symmetry import Symmetry


def _make_top_horizontal_bar(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    Nx: int,
    pointy_xmin: bool,
    pointy_xmax: bool,
) -> list[Face]:
    assert Nx >= 1

    dx = (x_max - x_min) / Nx
    dy = y_max - y_min

    assert dy < dx  # Otherwise the angles don't work

    faces = []
    for i in range(Nx):
        I = Vertex((i + 1) * dx + x_min, y_max)
        II = Vertex(i * dx + x_min, y_max)
        III = Vertex(i * dx + x_min, y_min)
        IV = Vertex((i + 1) * dx + x_min, y_min)

        if i == 0 and pointy_xmin:
            III = Vertex(x_min + dy, y_min)
        if i == Nx - 1 and pointy_xmax:
            IV = Vertex(x_max - dy, y_min)
        faces.append(
            Face(
                Wire(
                    [Segment(I, II), Segment(II, III), Segment(III, IV), Segment(IV, I)]
                )
            )
        )

    # Flip faces so they are going counter-clockwise
    faces.reverse()
    return faces


def _make_bottom_horizontal_bar(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    Nx: int,
    pointy_xmin: bool,
    pointy_xmax: bool,
) -> list[Face]:
    assert Nx >= 1

    dx = (x_max - x_min) / Nx
    dy = y_max - y_min

    assert dy < dx  # Otherwise the angles don't work

    faces = []
    for i in range(Nx):
        I = Vertex((i + 1) * dx + x_min, y_max)
        II = Vertex(i * dx + x_min, y_max)
        III = Vertex(i * dx + x_min, y_min)
        IV = Vertex((i + 1) * dx + x_min, y_min)

        if i == 0 and pointy_xmin:
            II = Vertex(x_min + dy, y_max)
        if i == Nx - 1 and pointy_xmax:
            I = Vertex(x_max - dy, y_max)
        faces.append(
            Face(
                Wire(
                    [Segment(I, II), Segment(II, III), Segment(III, IV), Segment(IV, I)]
                )
            )
        )

    return faces


def _make_left_vertical_bar(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    Ny: int,
    pointy_ymin: bool,
    pointy_ymax: bool,
) -> list[Face]:
    assert Ny >= 1

    dy = (y_max - y_min) / Ny
    dx = x_max - x_min

    assert dx < dy  # Otherwise the angles don't work

    faces = []
    # Loop adds faces from low y to upper y
    for i in range(Ny):
        I = Vertex(x_max, (i + 1) * dy + y_min)
        II = Vertex(x_min, (i + 1) * dy + y_min)
        III = Vertex(x_min, i * dy + y_min)
        IV = Vertex(x_max, i * dy + y_min)

        if i == 0 and pointy_ymin:
            IV = Vertex(x_max, y_min + dx)
        if i == Ny - 1 and pointy_ymax:
            I = Vertex(x_max, y_max - dx)
        faces.append(
            Face(
                Wire(
                    [Segment(I, II), Segment(II, III), Segment(III, IV), Segment(IV, I)]
                )
            )
        )

    # Flip faces so they are going counter-clockwise
    faces.reverse()
    return faces


def _make_right_vertical_bar(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    Ny: int,
    pointy_ymin: bool,
    pointy_ymax: bool,
) -> list[Face]:
    assert Ny >= 1

    dy = (y_max - y_min) / Ny
    dx = x_max - x_min

    assert dx < dy  # Otherwise the angles don't work

    faces = []
    # Loop adds faces from low y to upper y
    for i in range(Ny):
        I = Vertex(x_max, (i + 1) * dy + y_min)
        II = Vertex(x_min, (i + 1) * dy + y_min)
        III = Vertex(x_min, i * dy + y_min)
        IV = Vertex(x_max, i * dy + y_min)

        if i == 0 and pointy_ymin:
            III = Vertex(x_min, y_min + dx)
        if i == Ny - 1 and pointy_ymax:
            II = Vertex(x_min, y_max - dx)
        faces.append(
            Face(
                Wire(
                    [Segment(I, II), Segment(II, III), Segment(III, IV), Segment(IV, I)]
                )
            )
        )

    return faces


def ensleeve(
    tile: SRCollection,
    symmetry: Symmetry,
    width: float,
    max_length: float,
    xs: CrossSection,
    user_id: int = 0,
) -> None:
    """
    Takes collection of source regions, and adds a surrounding set of soure
    regions to "ensleeve" the cell or geometry in a box.

    Paramters
    ---------
    tile : SRCollection
        Collesion of source regions to ensleeve.
    symmetry : Symmetry
        The symmetry of the provided tile, so only a portion of the perimiter
        will be ensleeved.
    width : float
        Width of the new box around the source regions.
    max_length : float
        Maximum length of the new source regions. If the value is zero or
        negative, only one large source region will be added.
    xs : CrossSection
        The cross section for the new source regions.
    user_id : int
        User ID for each of the new source regions. Must be an integer >= 0.
        Default value is 0.
    """
    if width <= 0.0:
        raise ValueError("Width must be > 0.")
    if user_id < 0:
        raise ValueError("User ID must be >= 0.")

    # Get the bounding box for the set of source regions. We assume they for a rectilinear geometry, but make not checks regarding this.
    bb: BoundingBox = tile.source_regions[0].face.bounding_box
    for i in range(1, len(tile.source_regions)):
        bb.expand(tile.source_regions[i].face.bounding_box)

    # Compute the number of faces along each direction
    if max_length > 0.0:
        Nx = int(round((bb.high.x - bb.low.x) / max_length))
        Ny = int(round((bb.high.y - bb.low.y) / max_length))
    else:
        Nx = 1
        Ny = 1

    # With the bounding box, we know the dimensions of the current tile.
    # We initialize an empty array to hold all faces
    faces = []

    # Get the right vertical bar
    if symmetry in (
        Symmetry.FULL,
        Symmetry.HALF_I,
        Symmetry.HALF_IV,
        Symmetry.HALF_XP,
        Symmetry.HALF_YP,
        Symmetry.HALF_YN,
        Symmetry.OCT_1,
        Symmetry.OCT_8,
    ):
        pointy_ymin = True
        pointy_ymax = True
        y_min = bb.low.y - width
        y_max = bb.high.y + width
        if symmetry in (Symmetry.HALF_YN, Symmetry.OCT_8):
            pointy_ymax = False
            y_max = bb.high.y
        if symmetry in (Symmetry.HALF_YP, Symmetry.OCT_1):
            pointy_ymin = False
            y_min = bb.low.y
        faces += _make_right_vertical_bar(
            bb.high.x, bb.high.x + width, y_min, y_max, Ny, pointy_ymin, pointy_ymax
        )

    # Get the top horizontal bar
    if symmetry in (
        Symmetry.FULL,
        Symmetry.HALF_I,
        Symmetry.HALF_II,
        Symmetry.HALF_XP,
        Symmetry.HALF_YP,
        Symmetry.HALF_XN,
        Symmetry.OCT_2,
        Symmetry.OCT_3,
    ):
        pointy_xmin = True
        pointy_xmax = True
        x_min = bb.low.x - width
        x_max = bb.high.x + width
        if symmetry in (Symmetry.HALF_XN, Symmetry.OCT_3):
            pointy_xmax = False
            x_max = bb.high.x
        if symmetry in (Symmetry.HALF_XP, Symmetry.OCT_2):
            pointy_xmin = False
            x_min = bb.low.x
        faces += _make_top_horizontal_bar(
            x_min, x_max, bb.high.y, bb.high.y + width, Nx, pointy_xmin, pointy_xmax
        )

    # Get the left vertical bar
    if symmetry in (
        Symmetry.FULL,
        Symmetry.HALF_II,
        Symmetry.HALF_III,
        Symmetry.HALF_YP,
        Symmetry.HALF_YN,
        Symmetry.HALF_XN,
        Symmetry.OCT_4,
        Symmetry.OCT_5,
    ):
        pointy_ymin = True
        pointy_ymax = True
        y_min = bb.low.y - width
        y_max = bb.high.y + width
        if symmetry in (Symmetry.HALF_YN, Symmetry.OCT_5):
            pointy_ymax = False
            y_max = bb.high.y
        if symmetry in (Symmetry.HALF_YP, Symmetry.OCT_4):
            pointy_ymin = False
            y_min = bb.low.y
        faces += _make_left_vertical_bar(
            bb.low.x - width, bb.low.x, y_min, y_max, Ny, pointy_ymin, pointy_ymax
        )

    # Get the bottom horizontal bar
    if symmetry in (
        Symmetry.FULL,
        Symmetry.HALF_III,
        Symmetry.HALF_IV,
        Symmetry.HALF_XN,
        Symmetry.HALF_XP,
        Symmetry.HALF_YN,
        Symmetry.OCT_6,
        Symmetry.OCT_7,
    ):
        pointy_xmin = True
        pointy_xmax = True
        x_min = bb.low.x - width
        x_max = bb.high.x + width
        if symmetry in (Symmetry.HALF_XN, Symmetry.OCT_6):
            pointy_xmax = False
            x_max = bb.high.x
        if symmetry in (Symmetry.HALF_XP, Symmetry.OCT_7):
            pointy_xmin = False
            x_min = bb.low.x
        faces += _make_bottom_horizontal_bar(
            x_min, x_max, bb.low.y - width, bb.low.y, Nx, pointy_xmin, pointy_xmax
        )

    # Combine all new faces if we have full symmetry and an 0/negative max length
    if max_length <= 0.0 and symmetry == Symmetry.FULL:
        tmp_face = faces[0]
        for i in range(1, len(faces)):
            tmp_faces_uni = face_union(tmp_face, faces[i])
            assert len(tmp_faces_uni) == 1
            tmp_face = tmp_faces_uni[0]
        faces = [tmp_face]

    # Add all new source regions
    for f in faces:
        tile.append(SourceRegion(f, xs, user_id))
