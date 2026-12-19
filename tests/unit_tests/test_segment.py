import pytest
import pytest_check as check
import numpy as np
from scarabee.geo import Vertex, Direction, Ray, Segment

"""
Unit tests for Segment.
"""

class TestSegment:
    @pytest.fixture

    def test_segment_init(self):
        v1 = Vertex(0., 1.)
        v2 = Vertex(-2., 3.)
        s1 = Segment(v1, v2)

        check.equal(s1.start.x, 0.)
        check.equal(s1.start.y, 1.)
        check.equal(s1.end.x, -2.)
        check.equal(s1.end.y, 3.)

    def test_segment_area_length(self):
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        s1 = Segment(v1, v2)
        s2 = Segment(v2, v1)

        check.equal(s1.length, s2.length)
        check.equal(s1.length, np.sqrt(2.))
        
        # When we swap the end points, the area contributions should be negative
        check.equal(s1.area, -s2.area)
        check.equal(s1.area, 0.5*(v1.x*v2.y - v2.x*v1.y))

    def test_segment_bounding_box(self):
        v1 = Vertex(-5., 8.)
        v2 = Vertex(2., -6.)
        s1 = Segment(v1, v2)
        
        bb_s1 = s1.bounding_box
        check.equal(bb_s1.low.x, -5.)
        check.equal(bb_s1.low.y, -6.)
        check.equal(bb_s1.high.x, 2.)
        check.equal(bb_s1.high.y, 8.)

        v3 = Vertex(-25., -30.)
        v4 = Vertex(-224., -20.)
        s2 = Segment(v3, v4)
        
        bb_s2 = s2.bounding_box
        check.equal(bb_s2.low.x, -224.)
        check.equal(bb_s2.low.y, -30.)
        check.equal(bb_s2.high.x,-25.)
        check.equal(bb_s2.high.y, -20.)

    def test_segment_contains_vertex(self):
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        s1 = Segment(v1, v2)

        check.is_true(s1.contains_vertex(v1))
        check.is_true(s1.contains_vertex(v2))
        check.is_true(s1.contains_vertex(v1 + 0.5*Direction(1., 1.)))

        check.is_false(s1.contains_vertex(v1 + np.sqrt(2.1)*Direction(1., 1.)))
        check.is_false(s1.contains_vertex(v2 - np.sqrt(2.1)*Direction(1., 1.)))
        check.is_false(s1.contains_vertex(v1 + 0.5*Direction(1., -1.)))
        check.is_false(s1.contains_vertex(Vertex(0.999999, 0.999999)))

    def test_segment_point_at(self):
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        s1 = Segment(v1, v2)

        check.equal(s1.point_at(0.), v1)
        check.equal(s1.point_at(1.), v2)
        check.equal(s1.point_at(0.5), v1 + 0.5*s1.length*Direction(1., 1.))
        check.equal(s1.point_at(-2.), v1 - 2.*s1.length*Direction(1., 1.))
        check.equal(s1.point_at(2.), v1 + 2.*s1.length*Direction(1., 1.))
    
    def test_segment_parameter_at(self):
        # Uses points from the point_at test
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        s1 = Segment(v1, v2)

        check.equal(s1.parameter_at(v1), 0.)
        check.equal(s1.parameter_at(v2), 1.)
        check.equal(s1.parameter_at(v1 + 0.5*s1.length*Direction(1., 1.)), 0.5)
        check.equal(s1.parameter_at(v1 - 2.*s1.length*Direction(1., 1.)), -2.)
        check.equal(s1.parameter_at(v1 + 2.*s1.length*Direction(1., 1.)), 2.)

    def test_segment_ray_intersection(self):
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        s1 = Segment(v1, v2)
        
        # Ray which overlaps segment should have two None entries
        r1 = Ray(Vertex(0., 0.), Direction(1., 1.))
        i1 = s1.ray_intersection(r1)
        check.equal(len(i1), 2)
        check.is_none(i1[0])
        check.is_none(i1[1])
    
        # Paralle ray should have two None entries
        r2 = Ray(Vertex(0., 0.) - Vertex(0., 1.), Direction(1., 1.))
        i2 = s1.ray_intersection(r2)
        check.equal(len(i2), 2)
        check.is_none(i2[0])
        check.is_none(i2[1])

        # This ray crosses the segment at (1.2, 1.2)
        o3 = Vertex(1.5, -1.5)
        d3 = Direction(-1., 9.)
        r3 = Ray(o3, d3)
        i3 = s1.ray_intersection(r3)
        check.equal(len(i3), 2)
        check.is_true(Vertex(1.2, 1.2).approximately_equal(r3.point_at((1.2 - 1.5)/d3.x)))
        check.almost_equal(i3[0], (1.2 - 1.5)/d3.x)
        check.is_none(i3[1])

        # This ray does NOT cross the segment
        o4 = Vertex(1.5, -1.5)
        d4 = Direction(-1., 4.)
        r4 = Ray(o4, d4)
        i4 = s1.ray_intersection(r4)
        check.equal(len(i4), 2)
        check.is_none(i4[0])
        check.is_none(i4[1])

    def test_segment_tangent(self):
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        s1 = Segment(v1, v2)
        
        t1 = s1.tangent(v1)
        t1 /= t1.norm
        d1 = Direction(v2.x - v1.x, v2.y - v1.y)
        check.equal(t1.x, d1.x)
        check.equal(t1.y, d1.y)

        t2 = s1.tangent(v2)
        t2 /= t2.norm
        check.equal(t2.x, d1.x)
        check.equal(t2.y, d1.y)
        
        # For segment, tangent doesn't depend on point
        # Here is a random position
        t3 = s1.tangent(Vertex(100.*np.random.random(), 100.*np.random.random()))
        t3 /= t3.norm
        check.equal(t3.x, d1.x)
        check.equal(t3.y, d1.y)

    def test_segment_horizontal_ray_crossings(self):
        v1 = Vertex(1., 1.)
        v2 = Vertex(2., 2.)
        sp = Segment(v1, v2)
        sm = Segment(v2, v1)

        check.equal(sp.horizontal_ray_crossings(Vertex(0., 1.5)), 1)
        check.equal(sp.horizontal_ray_crossings(Vertex(0., 0.9)), 0)
        check.equal(sp.horizontal_ray_crossings(Vertex(0., 2.1)), 0)

        check.equal(sm.horizontal_ray_crossings(Vertex(0., 1.5)), -1)
        check.equal(sm.horizontal_ray_crossings(Vertex(0., 0.9)), 0)
        check.equal(sm.horizontal_ray_crossings(Vertex(0., 2.1)), 0)

