from .._scarabee.geo import (
    Vertex,
    Segment,
    Arc,
    Circle,
    Wire,
    Face,
    face_intersection,
)
import numpy as np

_PI = np.pi
_da = np.pi / 8.0

# Angle sweeps are ordered to match the region indexing used by Dragon
_angles_isect_m1: tuple[tuple[float, float], ...] = (
    (0.25 * _PI, 0.75 * _PI),
    (0.75 * _PI, 1.25 * _PI),
    (1.25 * _PI, 1.75 * _PI),
    (-0.25 * _PI, 0.25 * _PI),
)

_angles_isect_1: tuple[tuple[float, float], ...] = (
    (0.0, 0.5 * _PI),
    (0.5 * _PI, _PI),
    (_PI, 1.5 * _PI),
    (1.5 * _PI, 2.0 * _PI),
)

_angles_isect_2: tuple[tuple[float, float], ...] = (
    (0.0, 0.25 * _PI),
    (0.25 * _PI, 0.5 * _PI),
    (0.5 * _PI, 0.75 * _PI),
    (0.75 * _PI, _PI),
    (_PI, 1.25 * _PI),
    (1.25 * _PI, 1.5 * _PI),
    (1.5 * _PI, 1.75 * _PI),
    (1.75 * _PI, 2.0 * _PI),
)

_angles_isect_3_4: tuple[tuple[float, float], ...] = (
    (0.25 * _PI - _da, 0.5 * _PI - _da),
    (0.5 * _PI - _da, 0.75 * _PI - _da),
    (0.75 * _PI - _da, _PI - _da),
    (_PI - _da, 1.25 * _PI - _da),
    (1.25 * _PI - _da, 1.5 * _PI - _da),
    (1.5 * _PI - _da, 1.75 * _PI - _da),
    (1.75 * _PI - _da, 2.0 * _PI - _da),
    (0.0 - _da, 0.25 * _PI - _da),
)

# 16 sectors
_angles_isect_5: tuple[tuple[float, float], ...] = (
    (        0.,     _PI/8.),
    (    _PI/8.,  2.*_PI/8.),
    ( 2.*_PI/8.,  3.*_PI/8.),
    ( 3.*_PI/8.,  4.*_PI/8.),
    ( 4.*_PI/8.,  5.*_PI/8.),
    ( 5.*_PI/8.,  6.*_PI/8.),
    ( 6.*_PI/8.,  7.*_PI/8.),
    ( 7.*_PI/8.,  8.*_PI/8.),
    ( 8.*_PI/8.,  9.*_PI/8.),
    ( 9.*_PI/8., 10.*_PI/8.),
    (10.*_PI/8., 11.*_PI/8.),
    (11.*_PI/8., 12.*_PI/8.),
    (12.*_PI/8., 13.*_PI/8.),
    (13.*_PI/8., 14.*_PI/8.),
    (14.*_PI/8., 15.*_PI/8.),
    (15.*_PI/8., 16.*_PI/8.)
)


def carcell(
    lx: float, ly: float, radii: list[float], isect: int, jsect: int
) -> list[Face]:
    """
    Discretizes a Cartesian cell in a manner compatible with a fuel pin.

    This function mimics the carcell interface used in DRAGON-5.1, where the
    isect and jsect parameters have the same meanings. The set of Faces are
    returned are all centered at (0,0).

    +-------------+----------------+
    | isect value | Sectorization  |
    +=============+================+
    |     -1      | X              |
    +-------------+----------------+
    |      0      | none           |
    +-------------+----------------+
    |      1      | +              |
    +-------------+----------------+
    |      2      | X and +        |
    +-------------+----------------+
    |      3      | X and + tilted |
    |             |  22.5 degrees  |
    +-------------+----------------+
    |      4      | like 3, but    |
    |             | with windmill  |
    +-------------+----------------+
    |      5      | 16 angular     |
    |             | sectors        |
    +-------------+----------------+

    Parameters
    ----------
    lx : float
        Length of the cell along x.
    ly : float
        Length of the cell along y.
    radii : list[float]
        List of sorted radii for nested tubes.
    isect : int
        Parameter which indicates the sectorization to use for the cell.
    jsect : int
        The number of nested tubes which are not sectorized.

    Returns
    -------
    list[Face]
    """
    # Check values
    if lx <= 0.0:
        raise ValueError("lx must be > 0.")
    if ly <= 0.0:
        raise ValueError("ly must be > 0.")

    if len(radii) > 0:
        if not sorted(radii):
            raise ValueError("radii must be sorted.")
        elif radii[0] <= 0.0:
            raise ValueError("radii must be > 0.")
        elif radii[-1] > 0.5 * lx or radii[-1] > 0.5 * ly:
            raise ValueError("radii[-1] must be <= 0.5*lx and <= 0.5*ly.")
        elif isect in [-1, 0, 3, 4, 5] and (
            radii[-1] >= 0.5 * lx or radii[-1] >= 0.5 * ly
        ):
            raise ValueError(
                f"When isect = {isect}, radii[-1] must be < 0.5*lx and < 0.5*ly."
            )

    if isect not in [-1, 0, 1, 2, 3, 4, 5]:
        raise ValueError("isect must be in range [-1, 5].")

    if jsect < 0 or jsect > len(radii):
        raise ValueError("jsect must be in range [0, len(radii)].")

    if isect == 4 or isect == 5:
        # For the windmill mesh, we make sure that the aspec ratio is acceptable
        a = 0.25 * np.pi - _da
        d_top = 0.5 * ly / np.sin(a)
        d_right = 0.5 * lx / np.cos(a)
        if d_top <= d_right:
            raise ValueError(f"lx is too much larger than ly for isect = {isect}.")

        a = 0.5 * np.pi - _da
        d_top = 0.5 * ly / np.sin(a)
        d_right = 0.5 * lx / np.cos(a)
        if d_right <= d_top:
            raise ValueError(f"ly is too much larger than lx for isect = {isect}.")

    # isect = -1 : X cross
    # isect =  0 : No sectorization
    # isect =  1 : + cross
    # isect =  2 : X and + cross
    # isect =  3 : Tilted X and + cross
    # isect =  4 : isect 3 and cut corners (windmill mesh)
    # isect =  5 : 16 angular sectors
    # Angle sweeps used for arcs
    match isect:
        case -1:
            angle_sweeps = _angles_isect_m1
        case 0:
            angle_sweeps = ()
            jsect = len(radii)
        case 1:
            angle_sweeps = _angles_isect_1
        case 2:
            angle_sweeps = _angles_isect_2
        case 3:
            angle_sweeps = _angles_isect_3_4
        case 4:
            angle_sweeps = _angles_isect_3_4
        case 5:
            angle_sweeps = _angles_isect_5
        case _:
            raise ValueError(f"Invalid value of isect {isect}.")

    # List of scarabee.geo.Face objects to return
    out_faces: list[Face] = []

    # Create an origin vertex
    O = Vertex(0.0, 0.0)

    # Do the inner rings which aren't segmented
    for i in range(jsect):
        if i == 0:
            out_faces.append(Face(Wire([Circle(O, radii[0])])))
        else:
            out_faces.append(
                Face(Wire([Circle(O, radii[i])]), inner_wire=out_faces[-1].outer_wire)
            )

    # Now we do the outer rings which are segmented
    for i in range(jsect, len(radii)):
        for angle in angle_sweeps:
            outer_arc = Arc(O, radii[i], angle[0], angle[1])
            if i == 0:
                inner_arc = None
                first_seg = Segment(O, outer_arc.start)
                second_seg = Segment(outer_arc.end, O)
                out_faces.append(Face(Wire([first_seg, outer_arc, second_seg])))
            else:
                # We need to saw the arc angles so that it goes in the clockwise direction
                inner_arc = Arc(O, radii[i - 1], angle[1], angle[0])
                first_seg = Segment(inner_arc.end, outer_arc.start)
                second_seg = Segment(outer_arc.end, inner_arc.start)
                out_faces.append(
                    Face(Wire([inner_arc, first_seg, outer_arc, second_seg]))
                )

    # At this point, we make the moderator faces on the outside.
    # We start by making a single face which is the union of all the regions outside the tubes.
    in_wire: Wire | None = None
    if len(radii) > 0:
        in_wire = Wire([Circle(Vertex(0.0, 0.0), radii[-1])])
    perimeter = Wire(
        [
            Segment(Vertex(0.5 * lx, 0.5 * ly), Vertex(-0.5 * lx, 0.5 * ly)),
            Segment(Vertex(-0.5 * lx, 0.5 * ly), Vertex(-0.5 * lx, -0.5 * ly)),
            Segment(Vertex(-0.5 * lx, -0.5 * ly), Vertex(0.5 * lx, -0.5 * ly)),
            Segment(Vertex(0.5 * lx, -0.5 * ly), Vertex(0.5 * lx, 0.5 * ly)),
        ]
    )
    full_mod_face = Face(perimeter, inner_wire=in_wire)

    # This length is such that we can use it to make a "cutter" face which is
    # used to cut out portions of the pin cell square for outer faces.
    mlen = 2.0 * max(0.5 * lx, 0.5 * lx)

    if isect == 0:
        # No division out outer region
        out_faces.append(full_mod_face)
    elif isect != 4 and isect != 5:
        # All other division EXCEPT the windmill
        for angle in angle_sweeps:
            outer_arc = Arc(O, mlen, angle[0], angle[1])
            if len(radii) == 0:
                inner_arc = None
                first_seg = Segment(O, outer_arc.start)
                second_seg = Segment(outer_arc.end, O)
                cutter = Face(Wire([first_seg, outer_arc, second_seg]))
            else:
                # We need to saw the arc angles so that it goes in the clockwise direction
                inner_arc = Arc(O, radii[-1], angle[1], angle[0])
                first_seg = Segment(inner_arc.end, outer_arc.start)
                second_seg = Segment(outer_arc.end, inner_arc.start)
                cutter = Face(Wire([inner_arc, first_seg, outer_arc, second_seg]))

            mod_seg_faces = face_intersection(full_mod_face, cutter)
            assert len(mod_seg_faces) == 1
            out_faces.append(mod_seg_faces[0])
    elif isect == 4:
        # This large section is only for the windmill treatment (isect = 4)
        corner_faces: list[Face] = []

        # Special case for the windmill
        for a, angle in enumerate(angle_sweeps):
            if a in [0, 2, 4, 6]:
                # Get the points for the corner intersections
                if a == 0:
                    C = Vertex(0.5 * lx, 0.5 * ly)
                    d_to_V1 = C.x / np.cos(angle[0])
                    d_to_V2 = C.y / np.sin(angle[1])
                    V1 = Vertex(C.x, d_to_V1 * np.sin(angle[0]))
                    V2 = Vertex(d_to_V2 * np.cos(angle[1]), C.y)
                elif a == 2:
                    C = Vertex(-0.5 * lx, 0.5 * ly)
                    d_to_V1 = C.y / np.sin(angle[0])
                    d_to_V2 = C.x / np.cos(angle[1])
                    V1 = Vertex(d_to_V1 * np.cos(angle[0]), C.y)
                    V2 = Vertex(C.x, d_to_V2 * np.sin(angle[1]))
                elif a == 4:
                    C = Vertex(-0.5 * lx, -0.5 * ly)
                    d_to_V1 = C.x / np.cos(angle[0])
                    d_to_V2 = C.y / np.sin(angle[1])
                    V1 = Vertex(C.x, d_to_V1 * np.sin(angle[0]))
                    V2 = Vertex(d_to_V2 * np.cos(angle[1]), C.y)
                else:
                    C = Vertex(0.5 * lx, -0.5 * ly)
                    d_to_V1 = C.y / np.sin(angle[0])
                    d_to_V2 = C.x / np.cos(angle[1])
                    V1 = Vertex(d_to_V1 * np.cos(angle[0]), C.y)
                    V2 = Vertex(C.x, d_to_V2 * np.sin(angle[1]))

                # Now make the faces
                if len(radii) > 0:
                    inner_arc = Arc(O, radii[-1], angle[1], angle[0])
                    ia_start = inner_arc.start
                    ia_end = inner_arc.end
                    first_seg = Segment(ia_end, V1)
                    second_seg = Segment(V1, V2)
                    third_seg = Segment(V2, ia_start)
                    out_faces.append(
                        Face(Wire([inner_arc, first_seg, second_seg, third_seg]))
                    )
                else:
                    first_seg = Segment(O, V1)
                    second_seg = Segment(V1, V2)
                    third_seg = Segment(V2, O)
                    out_faces.append(Face(Wire([first_seg, second_seg, third_seg])))

                corner_faces.append(
                    Face(Wire([Segment(V1, C), Segment(C, V2), Segment(V2, V1)]))
                )
            else:
                # These angles don't get an extra windmill segment
                outer_arc = Arc(O, mlen, angle[0], angle[1])
                if len(radii) == 0:
                    inner_arc = None
                    first_seg = Segment(O, outer_arc.start)
                    second_seg = Segment(outer_arc.end, O)
                    cutter = Face(Wire([first_seg, outer_arc, second_seg]))
                else:
                    # We need to saw the arc angles so that it goes in the clockwise direction
                    inner_arc = Arc(O, radii[-1], angle[1], angle[0])
                    first_seg = Segment(inner_arc.end, outer_arc.start)
                    second_seg = Segment(outer_arc.end, inner_arc.start)
                    cutter = Face(Wire([inner_arc, first_seg, outer_arc, second_seg]))

                mod_seg_faces = face_intersection(full_mod_face, cutter)
                assert len(mod_seg_faces) == 1
                out_faces.append(mod_seg_faces[0])

        # Add the corner faces at the very end !
        out_faces += corner_faces
    else:
        # This section is only for 16 angular sectors (isect = 5)
        corner_faces: list[Face] = []

        # Special case for the windmill
        for a, angle in enumerate(angle_sweeps):
            if a in [1, 2, 5, 6, 9, 10, 13, 14]:
                # Get the points for the corner intersections
                if a == 1:
                    C = Vertex(0.5 * lx, 0.5 * ly)
                    d_to_V1 = C.x / np.cos(angle[0])
                    V1 = Vertex(C.x, d_to_V1 * np.sin(angle[0]))
                    V2 = Vertex(0.5*(V1.x + V1.y), 0.5*(V1.x + V1.y))
                elif a == 2:
                    C = Vertex(0.5 * lx, 0.5 * ly)
                    d_to_V2 = C.y / np.sin(angle[1])
                    V2 = Vertex(d_to_V2 * np.cos(angle[1]), C.y)
                    V1 = Vertex(0.5*(V2.x + V2.y), 0.5*(V2.x + V2.y))
                elif a == 5:
                    C = Vertex(-0.5 * lx, 0.5 * ly)
                    d_to_V1 = C.y / np.sin(angle[0])
                    V1 = Vertex(d_to_V1 * np.cos(angle[0]), C.y)
                    V2 = Vertex(0.5*(V1.x - V1.y), -0.5*(V1.x - V1.y))
                elif a == 6:
                    C = Vertex(-0.5 * lx, 0.5 * ly)
                    d_to_V2 = C.x / np.cos(angle[1])
                    V2 = Vertex(C.x, d_to_V2 * np.sin(angle[1]))
                    V1 = Vertex(0.5*(V2.x - V2.y), -0.5*(V2.x - V2.y))
                elif a == 9:
                    C = Vertex(-0.5 * lx, -0.5 * ly)
                    d_to_V1 = C.x / np.cos(angle[0])
                    V1 = Vertex(C.x, d_to_V1 * np.sin(angle[0]))
                    V2 = Vertex(0.5*(V1.x + V1.y), 0.5*(V1.x + V1.y))
                elif a == 10:
                    C = Vertex(-0.5 * lx, -0.5 * ly)
                    d_to_V2 = C.y / np.sin(angle[1])
                    V2 = Vertex(d_to_V2 * np.cos(angle[1]), C.y)
                    V1 = Vertex(0.5*(V2.x + V2.y), 0.5*(V2.x + V2.y))
                elif a == 13:
                    C = Vertex(0.5 * lx, -0.5 * ly)
                    d_to_V1 = C.y / np.sin(angle[0])
                    V1 = Vertex(d_to_V1 * np.cos(angle[0]), C.y)
                    V2 = Vertex(0.5*(V1.x - V1.y), -0.5*(V1.x - V1.y))
                else:
                    C = Vertex(0.5 * lx, -0.5 * ly)
                    d_to_V2 = C.x / np.cos(angle[1])
                    V2 = Vertex(C.x, d_to_V2 * np.sin(angle[1]))
                    V1 = Vertex(0.5*(V2.x - V2.y), -0.5*(V2.x - V2.y))

                # Now make the faces
                if len(radii) > 0:
                    inner_arc = Arc(O, radii[-1], angle[1], angle[0])
                    ia_start = inner_arc.start
                    ia_end = inner_arc.end
                    first_seg = Segment(ia_end, V1)
                    second_seg = Segment(V1, V2)
                    third_seg = Segment(V2, ia_start)
                    out_faces.append(
                        Face(Wire([inner_arc, first_seg, second_seg, third_seg]))
                    )
                else:
                    first_seg = Segment(O, V1)
                    second_seg = Segment(V1, V2)
                    third_seg = Segment(V2, O)
                    out_faces.append(Face(Wire([first_seg, second_seg, third_seg])))

                corner_faces.append(
                    Face(Wire([Segment(V1, C), Segment(C, V2), Segment(V2, V1)]))
                )
            else:
                # These angles don't get an extra windmill segment
                outer_arc = Arc(O, mlen, angle[0], angle[1])
                if len(radii) == 0:
                    inner_arc = None
                    first_seg = Segment(O, outer_arc.start)
                    second_seg = Segment(outer_arc.end, O)
                    cutter = Face(Wire([first_seg, outer_arc, second_seg]))
                else:
                    # We need to saw the arc angles so that it goes in the clockwise direction
                    inner_arc = Arc(O, radii[-1], angle[1], angle[0])
                    first_seg = Segment(inner_arc.end, outer_arc.start)
                    second_seg = Segment(outer_arc.end, inner_arc.start)
                    cutter = Face(Wire([inner_arc, first_seg, outer_arc, second_seg]))

                mod_seg_faces = face_intersection(full_mod_face, cutter)
                assert len(mod_seg_faces) == 1
                out_faces.append(mod_seg_faces[0])

        # Add the corner faces at the very end !
        out_faces += corner_faces

    return out_faces
