import pytest
import pytest_check as check
import numpy as np
from scarabee.geo import Direction, Vertex

"""
Unit tests for Direction.
"""

class TestDirection:
    @pytest.fixture

    def test_direction_init(self):
        d = Direction(2., 3.)
        l = np.hypot(2., 3.)

        check.equal(d.x, 2. / l)
        check.equal(d.y, 3. / l)
        check.equal(d.norm, 1.)

    def test_direction_dot(self):
        d1 = Direction(2., -3.)
        d2 = Direction(5., 8.)
        check.equal(d1.dot(d2), d1.x*d2.x + d1.y*d2.y)

        v = Vertex(5., 8.)
        check.equal(d1.dot(v), v.x*d1.x + v.y*d1.y)

    def test_direction_cross(self):
        d1 = Direction(2., -3.)
        d2 = Direction(5., 8.)
        v = Vertex(-4., -8.)

        check.equal(d1.cross(d2), d1.x*d2.y - d2.x*d1.y)
        check.equal(d1.cross(v), d1.x*v.y - v.x*d1.y)

    def test_direction_comparison(self):
        d1 = Direction(2., -3.)
        d2 = Direction(2., -3.)
        d3 = Direction(-2., 3.)

        check.equal(d1, d2)
        check.not_equal(d1, d3)
    
    def test_vertex_arithmetic(self):
        d1 = Direction(1., 2.)
        d2 = Direction(5., -6.)

        d1_d2_sum = d1 + d2
        check.equal(d1_d2_sum.x, d1.x + d2.x)
        check.equal(d1_d2_sum.y, d1.y + d2.y)

        d1_d2_diff = d1 - d2
        check.equal(d1_d2_diff.x, d1.x - d2.x)
        check.equal(d1_d2_diff.y, d1.y - d2.y)

        d1_t_3 = d1 * 3.
        check.equal(d1_t_3.x, d1.x * 3.)
        check.equal(d1_t_3.y, d1.y * 3.)

        d1_3_t = 3. * d1
        check.equal(d1_3_t.x, d1.x * 3.)
        check.equal(d1_3_t.y, d1.y * 3.)

        d1_d_3 = d1_t_3 / 3.
        check.equal(d1_d_3.x, d1.x)
        check.equal(d1_d_3.y, d1.y)
