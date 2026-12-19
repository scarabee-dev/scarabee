import pytest
import pytest_check as check
import numpy as np
from scarabee.geo import VertexLocation, Vertex, Direction, Ray, BoundingBox

"""
Unit tests for BoudingBox.
"""

class TestBoundingBox:
    @pytest.fixture

    def test_bounding_box_init(self):
        low = Vertex(-1., -2.)
        high = Vertex(3., 4.)
        bb = BoundingBox(low, high) 

        check.equal(bb.low.x, low.x)
        check.equal(bb.low.y, low.y)
        check.equal(bb.high.x, high.x)
        check.equal(bb.high.y, high.y)

        check.raises(BoundingBox(high, low))

    def test_bounding_box_locate_vertex(self):
        low = Vertex(-1., -2.)
        high = Vertex(3., 4.)
        bb = BoundingBox(low, high) 

        check.equal(bb.locate_vertex(Vertex(0., 0.)), VertexLocation.Inside)
        check.equal(bb.locate_vertex(Vertex(-1.+1.E-10, -2.+1.E-10)), VertexLocation.Inside)

        # Corners
        check.equal(bb.locate_vertex(Vertex(-1., -2.)), VertexLocation.Boundary)
        check.equal(bb.locate_vertex(Vertex(-1., 4.)), VertexLocation.Boundary)
        check.equal(bb.locate_vertex(Vertex(3., -2.)), VertexLocation.Boundary)
        check.equal(bb.locate_vertex(Vertex(3., 4.)), VertexLocation.Boundary)

        # Sides
        check.equal(bb.locate_vertex(Vertex(0., -2.)), VertexLocation.Boundary)
        check.equal(bb.locate_vertex(Vertex(0., 4.)), VertexLocation.Boundary)
        check.equal(bb.locate_vertex(Vertex(-1., 0.)), VertexLocation.Boundary)
        check.equal(bb.locate_vertex(Vertex(3., 0.)), VertexLocation.Boundary)
        
        # Outside
        check.equal(bb.locate_vertex(Vertex(-2., 0.)), VertexLocation.Outside)
        check.equal(bb.locate_vertex(Vertex(4., 0.)), VertexLocation.Outside)
        check.equal(bb.locate_vertex(Vertex(0., -3.)), VertexLocation.Outside)
        check.equal(bb.locate_vertex(Vertex(0., 5.)), VertexLocation.Outside)

    def test_bounding_box_locate_ray(self):
        low = Vertex(-1., -2.)
        high = Vertex(3., 4.)
        bb = BoundingBox(low, high) 

        I = Direction(1., 1.)
        II = Direction(-1., 1.)
        III = Direction(-1., -1.)
        IV = Direction(1., -1.)

        check.equal(bb.locate_ray(Ray(Vertex(0., 0.), I)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(-1.+1.E-10, -2.+1.E-10), I)), VertexLocation.Inside)

        # Corners
        check.equal(bb.locate_ray(Ray(Vertex(-1., -2.), I)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(-1., -2.), III)), VertexLocation.Outside)

        check.equal(bb.locate_ray(Ray(Vertex(-1., 4.), IV)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(-1., 4.), II)), VertexLocation.Outside)

        check.equal(bb.locate_ray(Ray(Vertex(3., -2.), II)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(3., -2.), IV)), VertexLocation.Outside)

        check.equal(bb.locate_ray(Ray(Vertex(3., 4.), III)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(3., 4.), I)), VertexLocation.Outside)

        # Sides
        check.equal(bb.locate_ray(Ray(Vertex(0., -2.), I)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(0., -2.), II)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(0., -2.), III)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(0., -2.), IV)), VertexLocation.Outside)


        check.equal(bb.locate_ray(Ray(Vertex(0., 4.), III)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(0., 4.), IV)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(0., 4.), I)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(0., 4.), II)), VertexLocation.Outside)

        check.equal(bb.locate_ray(Ray(Vertex(-1., 0.), I)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(-1., 0.), IV)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(-1., 0.), II)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(-1., 0.), III)), VertexLocation.Outside)

        check.equal(bb.locate_ray(Ray(Vertex(3., 0.), II)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(3., 0.), III)), VertexLocation.Inside)
        check.equal(bb.locate_ray(Ray(Vertex(3., 0.), I)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(3., 0.), IV)), VertexLocation.Outside)
        
        # Outside
        xp = Direction(1., 0.)
        xn = Direction(-1., 0.)
        yp = Direction(0., 1.)
        yn = Direction(0., -1.)
        check.equal(bb.locate_ray(Ray(Vertex(-3., 0.), xp)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(4., 0.), xn)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(0., -3.), yp)), VertexLocation.Outside)
        check.equal(bb.locate_ray(Ray(Vertex(0., 5.), yn)), VertexLocation.Outside)

    def test_bounding_box_expand(self):
        bb = BoundingBox(Vertex(-1., -2.), Vertex(3., 4.)) 
        
        # This expansion shouldn't do anything
        bb.expand(BoundingBox(Vertex(-0.5, -1.), Vertex(2., 3.)))
        check.equal(bb.low.x, -1.)
        check.equal(bb.low.y, -2.)
        check.equal(bb.high.x, 3.)
        check.equal(bb.high.y, 4.)

        # This should expand high
        bb.expand(BoundingBox(Vertex(-0.5, -1.), Vertex(5., 6.)))
        check.equal(bb.low.x, -1.)
        check.equal(bb.low.y, -2.)
        check.equal(bb.high.x, 5.)
        check.equal(bb.high.y, 6.)

        # This should expand low
        bb.expand(BoundingBox(Vertex(-7., -8.), Vertex(2., 3.)))
        check.equal(bb.low.x, -7.)
        check.equal(bb.low.y, -8.)
        check.equal(bb.high.x, 5.)
        check.equal(bb.high.y, 6.)
