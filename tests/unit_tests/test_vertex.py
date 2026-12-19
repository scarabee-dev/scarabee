import pytest
import pytest_check as check
import numpy as np
from scarabee.geo import Vertex, Direction

"""
Unit tests for Vertex.
"""

class TestVertex:
    @pytest.fixture

    def test_vertex_init(self):
        v = Vertex(2., 3.)

        check.equal(v.x, 2.)
        check.equal(v.y, 3.)
        check.equal(v.norm, np.hypot(2., 3.))

    def test_vertex_dot(self):
        v1 = Vertex(2., -3.)
        v2 = Vertex(5., 8.)
        check.equal(v1.dot(v2), 2.*5. - 3.*8.)

        d = Direction(5., 8.)
        check.equal(v1.dot(d), 2.*d.x - 3.*d.y)

    def test_vertex_cross(self):
        v1 = Vertex(2., -3.)
        v2 = Vertex(5., 8.)
        d = Direction(-4., -8.)

        check.equal(v1.cross(v2), v1.x*v2.y - v2.x*v1.y)
        check.equal(v1.cross(d), v1.x*d.y - d.x*v1.y)

    def test_vertex_comparison(self):
        v1 = Vertex(2., -3.)
        v2 = Vertex(2., -3.)
        v3 = Vertex(-2., 3.)

        check.equal(v1, v2)
        check.not_equal(v1, v3)

    def test_vertex_arithmetic(self):
        v1 = Vertex(1., 2.)
        v2 = Vertex(5., -6.)

        v1 += v2
        check.equal(v1.x, 6.)
        check.equal(v1.y, -4.)

        v1 -= v2
        check.equal(v1.x, 1.)
        check.equal(v1.y, 2.)

        v1 *= 3.
        check.equal(v1.x, 3.)
        check.equal(v1.y, 6.)

        v1 /= 3.
        check.equal(v1.x, 1.)
        check.equal(v1.y, 2.)


        v1_v2_sum = v1 + v2
        check.equal(v1_v2_sum.x, 6.)
        check.equal(v1_v2_sum.y, -4.)

        v1_v2_diff = v1_v2_sum - v2
        check.equal(v1_v2_diff.x, 1.)
        check.equal(v1_v2_diff.y, 2.)

        v1_t_3 = v1 * 3.
        check.equal(v1_t_3.x, 3.)
        check.equal(v1_t_3.y, 6.)

        v1_3_t = 3. * v1
        check.equal(v1_3_t.x, 3.)
        check.equal(v1_3_t.y, 6.)


        v1_d_3 = v1_t_3 / 3.
        check.equal(v1_d_3.x, 1.)
        check.equal(v1_d_3.y, 2.)
