#include <geo/vertex.hpp>
#include <geo/direction.hpp>
#include <geo/vertex_location.hpp>
#include <geo/ray.hpp>
#include <geo/bounding_box.hpp>
#include <geo/edge.hpp>
#include <geo/wire.hpp>
#include <geo/face.hpp>
#include <geo/svg.hpp>
#include <geo/boolean.hpp>
#include <geo/source_region.hpp>
#include <geo/geometry.hpp>
#include <geo/plotter.hpp>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace scarabee::geo;

// Initialization of the static private ID counter from SourceRegion
std::atomic<std::uint32_t> scarabee::geo::SourceRegion::id_counter_{0};

void init_VertexLocation(py::module& m) {
  py::enum_<VertexLocation>(m, "VertexLocation")
      .value("Boundary", VertexLocation::Boundary)
      .value("Inside", VertexLocation::Inside)
      .value("Outside", VertexLocation::Outside);
}

void init_Vertex(py::module& m) {
  py::class_<Vertex>(m, "Vertex",
                     "A Vertex represents an arbirary point or vector in 2D "
                     "Cartesian coordinates.")
      .def(py::init<double, double>(),
           "Creates a Vertex from the 2D Cartesian coordinates.\n\n"
           "Parameters\n"
           "----------\n"
           "x : float\n"
           "    x coordinate\n"
           "y : float\n"
           "    y coordinate\n",
           py::arg("x"), py::arg("y"))
      .def_property_readonly("norm", &Vertex::norm,
                             "Distance of the Vertex from the origin, or the "
                             "length when interpreted as a vector.")
      .def_readonly("x", &Vertex::x, "x component of the Vertex.")
      .def_readonly("y", &Vertex::y, "y component of the Vertex.")
      .def("dot", &Vertex::dot,
           "Computes the scalar product with another Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Other Vertex with which to take the scalar product.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "  Result of the scalar product.\n",
           py::arg("v"))
      .def(
          "dot",
          [](const Vertex& self, const Direction& d) { return d.dot(self); },
          "Computes the scalar product with a Direction.\n\n"
          "Parameters\n"
          "----------\n"
          "d : Direction\n"
          "    Direction with which to take the scalar product.\n\n"
          "Returns\n"
          "-------\n"
          "float\n"
          "  Result of the scalar product.\n",
          py::arg("d"))
      .def("cross", &Vertex::cross,
           "Computes the cross product with another Vertex.\n\n"
           "Since a Vertex is in 2D space, the cross product only contains a "
           "component along the z-axis which is not present in the Vertex. As "
           "such, it is returned as a float.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with which to take the scalar product.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "  Result of the cross product.\n",
           py::arg("v"))
      .def(
          "cross",
          [](const Vertex& self, const Direction& d) { return -d.cross(self); },
          "Computes the cross product with a Direction.\n\n"
          "Since a Vertex is in 2D space, the cross product only contains a "
          "component along the z-axis which is not present in the Vertex. As "
          "such, it is returned as a float.\n\n"
          "Parameters\n"
          "----------\n"
          "d : Direction\n"
          "    Direction with which to take the scalar product.\n\n"
          "Returns\n"
          "-------\n"
          "float\n"
          "  Result of the cross product.\n",
          py::arg("d"))
      .def("approximately_equal", &Vertex::approximately_equal,
           "Determines if two Vertex objects are approximately equal, to "
           "within a small tolerance.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with which to perform the comparison.\n\n"
           "Returns\n"
           "-------\n"
           "bool\n"
           "  Result of the comparison.\n",
           py::arg("v"))
      .def("__repr__",
           [](const Vertex& self) {
             std::stringstream out;
             out << "(" << self.x << ", " << self.y << ")";
             return out.str();
           })
      .def("__eq__", &Vertex::operator==)
      .def("__ne__", &Vertex::operator!=)
      .def("__neg__", py::overload_cast<>(&Vertex::operator-, py::const_))
      .def("__iadd__)", &Vertex::operator+=)
      .def("__isub__", &Vertex::operator-=)
      .def("__imul__", &Vertex::operator*=)
      .def("__itruediv__", &Vertex::operator/=)
      .def("__add__", &Vertex::operator+)
      .def("__add__",
           [](const Vertex& self, const Direction& d) { return d + self; })
      .def("__sub__",
           py::overload_cast<const Vertex&>(&Vertex::operator-, py::const_))
      .def("__sub__",
           [](const Vertex& self, const Direction& d) {
             return Vertex(self.x - d.x(), self.y - d.y());
           })
      .def("__mul__", &Vertex::operator*)
      .def("__rmul__", [](const Vertex& v, double d) { return d * v; })
      .def("__truediv__", &Vertex::operator/)
      .def(py::pickle([](const Vertex& v) { return py::make_tuple(v.x, v.y); },
                      [](py::tuple t) {
                        return Vertex(t[0].cast<double>(), t[1].cast<double>());
                      }));
}

void init_Directn(py::module& m) {
  py::class_<Direction>(m, "Direction",
                        "A Direction represents an arbirary vector in 2D "
                        "Cartesian coordinates with unit length.")
      .def(py::init<double, double>(),
           "Creates a Direction from the 2D Cartesian coordinates.\n\n"
           "Parameters\n"
           "----------\n"
           "x : float\n"
           "    x coordinate\n"
           "y : float\n"
           "    y coordinate\n",
           py::arg("x"), py::arg("y"))
      .def_property_readonly(
          "norm", [](const Direction& self) { return self.norm(); },
          "Length of the Direction. Is always 1.")
      .def_property_readonly("x", &Direction::x,
                             "x component of the Direction.")
      .def_property_readonly("y", &Direction::y,
                             "y component of the Direction.")
      .def("dot", py::overload_cast<const Vertex&>(&Direction::dot, py::const_),
           "Computes the scalar product with a Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with which to take the scalar product.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "  Result of the scalar product.\n",
           py::arg("v"))
      .def("dot",
           py::overload_cast<const Direction&>(&Direction::dot, py::const_),
           "Computes the scalar product with another Direction.\n\n"
           "Parameters\n"
           "----------\n"
           "d : Direction\n"
           "    Direction with which to take the scalar product.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "  Result of the scalar product.\n",
           py::arg("d"))
      .def("cross",
           py::overload_cast<const Vertex&>(&Direction::cross, py::const_),
           "Computes the cross product with a Vertex.\n\n"
           "Since a Direction/Vertex is in 2D space, the cross product only "
           "contains a "
           "component along the z-axis. As such, it is returned as a float.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with which to take the scalar product.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "  Result of the cross product.\n",
           py::arg("v"))
      .def(
          "cross",
          py::overload_cast<const Direction&>(&Direction::cross, py::const_),
          "Computes the cross product with another Direction.\n\n"
          "Since a Direction is in 2D space, the cross product only contains a "
          "component along the z-axis. As such, it is returned as a float.\n\n"
          "Parameters\n"
          "----------\n"
          "d : Direction\n"
          "    Direction with which to take the scalar product.\n\n"
          "Returns\n"
          "-------\n"
          "float\n"
          "  Result of the cross product.\n",
          py::arg("d"))
      .def("__repr__",
           [](const Direction& self) {
             std::stringstream out;
             out << "<<" << self.x() << ", " << self.y() << ">>";
             return out.str();
           })
      .def("__eq__", &Direction::operator==)
      .def("__ne__", &Direction::operator!=)
      .def("__neg__", py::overload_cast<>(&Direction::operator-, py::const_))
      .def("__add__",
           py::overload_cast<const Vertex&>(&Direction::operator+, py::const_))
      .def("__add__", py::overload_cast<const Direction&>(&Direction::operator+,
                                                          py::const_))
      .def("__sub__",
           py::overload_cast<const Vertex&>(&Direction::operator-, py::const_))
      .def("__sub__", py::overload_cast<const Direction&>(&Direction::operator-,
                                                          py::const_))
      .def("__mul__", &Direction::operator*)
      .def("__rmul__", [](const Direction& d, double c) { return c * d; })
      .def("__truediv__", &Direction::operator/)
      .def(py::pickle(
          [](const Direction& d) { return py::make_tuple(d.x(), d.y()); },
          [](py::tuple t) {
            return Direction(t[0].cast<double>(), t[1].cast<double>());
          }));
}

void init_Ray(py::module& m) {
  py::class_<Ray>(
      m, "Ray",
      "An object which holds an origin Vertex and a Direction of travel.")
      .def(py::init<>(
               [](const Vertex& o, const Direction& d) { return Ray{o, d}; }),
           "Creates a Ray from a Vertex for the origin and a Direction.\n\n"
           "Parameters\n"
           "----------\n"
           "origin : Vertex\n"
           "    Starting point for the Ray.\n"
           "direction : Direction\n"
           "    Direction of travel away from the origin.\n",
           py::arg("origin"), py::arg("direction"))
      .def_readwrite("origin", &Ray::origin, "Origin Vertex of the Ray.")
      .def_readwrite("direction", &Ray::direction,
                     "Direction of travel of the Ray.")
      .def("point_at", &Ray::point_at,
           "Compute the Vertex at a given distance along the Ray.\n\n"
           "Parameters\n"
           "----------\n"
           "t : float\n"
           "    Distance along the ray (could be negative).\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Vertex at distance t along the ray.\n",
           py::arg("t"))
      .def(py::pickle(
          [](const Ray& r) { return py::make_tuple(r.origin, r.direction); },
          [](py::tuple t) {
            return Ray(t[0].cast<Vertex>(), t[1].cast<Direction>());
          }));
}

void init_BoundingBox(py::module& m) {
  py::class_<BoundingBox>(m, "BoundingBox", "")
      .def(py::init<const Vertex&, const Vertex&>(),
           "Creates a BoundingBox from the lower-left and upper-right "
           "corners.\n\n"
           "Parameters\n"
           "----------\n"
           "low : Vertex\n"
           "    Coordinates for the lower-left corner.\n"
           "high : Vertex\n"
           "    Coordinates for the upper-right corner.\n",
           py::arg("low"), py::arg("right"))
      .def_readwrite("low", &BoundingBox::low, "Lower-left corner Vertex.")
      .def_readwrite("high", &BoundingBox::high, "Upper-right corner Vertex.")
      .def("locate_vertex", &BoundingBox::locate_vertex,
           "Determines the VertexLocation of a Vertex with respect to the "
           "BoundingBox.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex to interogate.\n\n"
           "Results\n"
           "-------\n"
           "VertexLocation\n"
           "    Location of v with respect to the BoundingBox.\n",
           py::arg("v"))
      .def("locate_ray", &BoundingBox::locate_ray,
           "Determines if a Ray is inside or outside the BoundingBox.\n\n"
           "The direciton of the ray is used to disambiguate the side, such "
           "that this method will never return VertexLocation.Boundary.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray to interogate.\n\n"
           "Results\n"
           "-------\n"
           "VertexLocation\n"
           "    Location of r with respect to the BoundingBox. Is either "
           "VertexLocation.Outside or VertexLocation.Inside; the value "
           "VertexLocation.Boundary cannot be returned.\n",
           py::arg("r"))
      .def("expand", &BoundingBox::expand,
           "Moves the lower-left and upper-right corners of the current "
           "BoundingBox to enclose another.\n\n"
           "Parameters\n"
           "----------\n"
           "bb : BoundingBox\n"
           "    New BoundingBox that would also be enclosed by the current "
           "BoundingBox.\n",
           py::arg("bb"))
      .def(py::pickle(
          [](const BoundingBox& bb) { return py::make_tuple(bb.low, bb.high); },
          [](py::tuple t) {
            return BoundingBox(t[0].cast<Vertex>(), t[1].cast<Vertex>());
          }));
}

void init_EdgeIntersectionType(py::module& m) {
  py::enum_<EdgeIntersectionType>(m, "EdgeIntersectionType")
      .value("None", EdgeIntersectionType::None)
      .value("Overlap", EdgeIntersectionType::Overlap)
      .value("Points", EdgeIntersectionType::Points);
}

void init_EdgeIntersection(py::module& m) {
  py::class_<EdgeIntersection>(m, "EdgeIntersection",
                               "Describes the intersection between two Edges.")
      .def(py::init<>([]() { return EdgeIntersection{}; }))
      .def_readwrite("type", &EdgeIntersection::type, "Type of intersection.")
      .def_readwrite("points", &EdgeIntersection::points,
                     "Vertices of edge intersections.")
      .def_property_readonly(
          "intersects_or_overlaps", &EdgeIntersection::intersects_or_overlaps,
          "Indicates if there is any intersection or overlap of two edges.")
      .def(py::pickle(
          [](const EdgeIntersection& ei) {
            return py::make_tuple(ei.type, ei.points);
          },
          [](py::tuple t) {
            EdgeIntersection out;
            out.type = t[0].cast<EdgeIntersectionType>();
            out.points = t[1].cast<std::vector<Vertex>>();
            return out;
          }));
}

auto init_Segment(py::module& m) {
  py::class_<Segment> seg(m, "Segment",
                          "A finite line between a start and end Vertex.");
  seg.def(py::init<const Vertex&, const Vertex&>(),
          "Creates a Segment from a start and end Vertex.\n\n"
          "Parameters\n"
          "----------\n"
          "s : Vertex\n"
          "    Start position.\n"
          "e : Vertex\n"
          "    End position.\n",
          py::arg("s"), py::arg("e"))
      .def_readonly("start", &Segment::start, "Starting Vertex of the Segment.")
      .def_readonly("end", &Segment::end, "Ending Vertex of the Segment.")
      .def_property_readonly("area", &Segment::area,
                             "Area contribution of a Segment, computed using "
                             "the Shoelace method.")
      .def_property_readonly("length", &Segment::length,
                             "Length of the Segment.")
      .def_property_readonly("bounding_box", &Segment::bounding_box,
                             "BoundingBox of the Segment.")
      .def("contains_vertex", &Segment::contains_vertex,
           "Determines if a Vertex is located on the Segment.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex to test.\n\n"
           "Returns\n"
           "-------\n"
           "bool\n"
           "    True if v is on the Segment, False otherwise.\n",
           py::arg("v"))
      .def("point_at", &Segment::point_at,
           "Computes the Vertex at a provided parameter.\n\n"
           "For a Segment, a parameter value of 0 yields the start Vertex, "
           "and "
           "a value of 1 yields the end Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "t : float\n"
           "    Parameter along the Segment.\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Vertex for the parameter t.\n",
           py::arg("t"))
      .def("parameter_at", &Segment::parameter_at,
           "Computes the parameter for a provided Vertex along the "
           "Segment.\n\n"
           "For a Vertex that is not aligned with the Segment, the "
           "resulting "
           "value is unreliable.\n\n"
           "Parameter\n"
           "---------\n"
           "v : Vertex\n"
           "    Vertex for which to obtain the parameter.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "    Parameter for the Vertex v.\n",
           py::arg("v"))
      .def("ray_intersection", &Segment::ray_intersection,
           "Computes the distances along a Ray where it would intersect the "
           "Segment.\n\nWhile this method returns a list with two optional "
           "float (i.e. float or None), there can only be at most one "
           "intersection with a Ray and a Segment, so the second entry is "
           "always None. A Ray which is parallel to the Segment (even if it "
           "overlaps) returns two None entries in the list.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray with which to compute the intersections.\n\n"
           "Returns\n"
           "-------\n"
           "list[float | None]\n"
           "    A list of the distances to intersections. The list always "
           "has "
           "two entries, and the second is always None for a Segment.\n",
           py::arg("r"))
      .def("tangent", &Segment::tangent,
           "Computes the tangent vector at a Vertex on the Segment.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex at which to compute the tangent.\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Tangent vector at v.\n",
           py::arg("v"))
      .def("horizontal_ray_crossings", &Segment::horizontal_ray_crossings,
           "Computes the winding number for the Segment at a given "
           "Vertex.\n\n"
           "The Winding number if computed by shooting a ray along the x "
           "axis. "
           "If it is an upward crossing (start.y < end.y), then 1 is "
           "returned; "
           "if it is a downward crossing (start.y > end.y), then -1 is "
           "returned; if the ray does not cross the Segment, 0 is "
           "returned.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with the y coordinate at which the winding number is "
           "computed.\n\n"
           "Returns\n"
           "-------\n"
           "int\n"
           "    Winding number contribuiton\n",
           py::arg("v"))
      .def(py::pickle(
          [](const Segment& s) { return py::make_tuple(s.start, s.end); },
          [](py::tuple t) {
            return Segment(t[0].cast<Vertex>(), t[1].cast<Vertex>());
          }));
  return seg;
}

auto init_Arc(py::module& m) {
  py::class_<Arc> arc(
      m, "Arc",
      "A portion of a circle, defined by a center, radius, and two angles.");
  arc.def(py::init<const Vertex&, double, double, double>(),
          "Creates an Arc from a center Vertex, radius, start angle and end "
          "angle.\n\n"
          "Parameters\n"
          "----------\n"
          "c : Vertex\n"
          "    Center position.\n"
          "r : float\n"
          "    Radius of the Arc.\n"
          "phi_start : float\n"
          "    Starting angle, in radians.\n"
          "phi_end : float\n"
          "    Ending angle, in radians.\n",
          py::arg("c"), py::arg("r"), py::arg("phi_start"), py::arg("phi_end"))
      .def_readonly("center", &Arc::center, "Center Vertex of the Arc.")
      .def_readonly("radius", &Arc::radius, "Radius of the Arc.")
      .def_readonly("phi_start", &Arc::phi_start, "Starting angle of the Arc.")
      .def_readonly("phi_end", &Arc::phi_end, "Ending angle of the Arc.")
      .def_property_readonly("sweep", &Arc::sweep,
                             "Signed angle covered by the Arc.")
      .def_property_readonly("start", &Arc::start,
                             "Vertex located at the beginning of the Arc.")
      .def_property_readonly("end", &Arc::end,
                             "Vertex located at the ending of the Arc.")
      .def_property_readonly("area", &Arc::area,
                             "Area contribution of an Arc, computed using "
                             "the Shoelace method.")
      .def_property_readonly("length", &Arc::length, "Length of the Arc.")
      .def_property_readonly("bounding_box", &Arc::bounding_box,
                             "BoundingBox of the Arc.")
      .def("contains_vertex", &Arc::contains_vertex,
           "Determines if a Vertex is located on the Arc.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex to test.\n\n"
           "Returns\n"
           "-------\n"
           "bool\n"
           "    True if v is on the Arc, False otherwise.\n",
           py::arg("v"))
      .def("point_at", &Arc::point_at,
           "Computes the Vertex at a provided parameter.\n\n"
           "For an Arc, a parameter value of 0 yields the start Vertex, "
           "and a value of 1 yields the end Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "t : float\n"
           "    Parameter along the Arc.\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Vertex for the parameter t.\n",
           py::arg("t"))
      .def("parameter_at", &Arc::parameter_at,
           "Computes the parameter for a provided Vertex along the Arc.\n\n"
           "For a Vertex that is not on the Arc, the resulting "
           "value is unreliable.\n\n"
           "Parameter\n"
           "---------\n"
           "v : Vertex\n"
           "    Vertex for which to obtain the parameter.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "    Parameter for the Vertex v.\n",
           py::arg("v"))
      .def("ray_intersection", &Arc::ray_intersection,
           "Computes the distances along a Ray where it would intersect the "
           "Arc.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray with which to compute the intersections.\n\n"
           "Returns\n"
           "-------\n"
           "list[float | None]\n"
           "    A list of the distances to intersections. The list always "
           "has two entries.\n",
           py::arg("r"))
      .def("tangent", &Arc::tangent,
           "Computes the tangent vector at a Vertex on the Arc.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex at which to compute the tangent.\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Tangent vector at v.\n",
           py::arg("v"))
      .def("horizontal_ray_crossings", &Arc::horizontal_ray_crossings,
           "Computes the winding number for the Arc at a given Vertex.\n\n"
           "The Winding number if computed by shooting a ray along the x axis. "
           "If it is an upward crossing (start.y < end.y), then 1 is returned; "
           "if it is a downward crossing (start.y > end.y), then -1 is "
           "returned; if the Ray does not cross the Arc, 0 is "
           "returned.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with the y coordinate at which the winding number is "
           "computed.\n\n"
           "Returns\n"
           "-------\n"
           "int\n"
           "    Winding number contribuiton\n",
           py::arg("v"))
      .def(py::pickle(
          [](const Arc& a) {
            return py::make_tuple(a.center, a.radius, a.phi_start, a.phi_end);
          },
          [](py::tuple t) {
            return Arc(t[0].cast<Vertex>(), t[1].cast<double>(),
                       t[2].cast<double>(), t[3].cast<double>());
          }));
  return arc;
}

auto init_Circle(py::module& m) {
  py::class_<Circle> circ(m, "Circle",
                          "An encoled edge defined by a center and a radius.");
  circ.def(py::init<const Vertex&, double>(),
           "Creates a Circle from a center Vertex and a radius.\n\n"
           "Parameters\n"
           "----------\n"
           "c : Vertex\n"
           "    Center position.\n"
           "r : float\n"
           "    Radius of the Circle.\n",
           py::arg("c"), py::arg("r"))
      .def_property_readonly(
          "start",
          [](const Circle& self) {
            return Vertex(self.center.x + self.radius, self.center.y);
          },
          "Vertex located at the beginning of the Circle.")
      .def_property_readonly(
          "end",
          [](const Circle& self) {
            return Vertex(self.center.x + self.radius, self.center.y);
          },
          "Vertex located at the ending of the Circle.")
      .def_property_readonly("area", &Circle::area,
                             "Area contribution of a Circle.")
      .def_property_readonly("length", &Circle::length, "Length of the Circle.")
      .def_property_readonly("bounding_box", &Circle::bounding_box,
                             "BoundingBox of the Circle.")
      .def("contains_vertex", &Circle::contains_vertex,
           "Determines if a Vertex is located on the Circle.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex to test.\n\n"
           "Returns\n"
           "-------\n"
           "bool\n"
           "    True if v is on the Circle, False otherwise.\n",
           py::arg("v"))
      .def("point_at", &Circle::point_at,
           "Computes the Vertex at a provided parameter.\n\n"
           "For a Circle, a parameter value of 0 yields the start Vertex, "
           "and a value of 1 yields the end Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "t : float\n"
           "    Parameter along the Circle.\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Vertex for the parameter t.\n",
           py::arg("t"))
      .def("parameter_at", &Circle::parameter_at,
           "Computes the parameter for a provided Vertex along the Circle.\n\n"
           "For a Vertex that is not on the Circle, the resulting "
           "value is unreliable.\n\n"
           "Parameter\n"
           "---------\n"
           "v : Vertex\n"
           "    Vertex for which to obtain the parameter.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "    Parameter for the Vertex v.\n",
           py::arg("v"))
      .def("ray_intersection", &Circle::ray_intersection,
           "Computes the distances along a Ray where it would intersect the "
           "Circle.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray with which to compute the intersections.\n\n"
           "Returns\n"
           "-------\n"
           "list[float | None]\n"
           "    A list of the distances to intersections. The list always "
           "has two entries.\n",
           py::arg("r"))
      .def("tangent", &Circle::tangent,
           "Computes the tangent vector at a Vertex on the Circle.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex at which to compute the tangent.\n\n"
           "Returns\n"
           "-------\n"
           "Vertex\n"
           "    Tangent vector at v.\n",
           py::arg("v"))
      .def("horizontal_ray_crossings", &Circle::horizontal_ray_crossings,
           "Computes the winding number for the Circle at a given Vertex.\n\n"
           "The Winding number if computed by shooting a ray along the x axis. "
           "If it is an upward crossing (start.y < end.y), then 1 is returned; "
           "if it is a downward crossing (start.y > end.y), then -1 is "
           "returned; if the Ray does not cross the Circle, 0 is "
           "returned.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex with the y coordinate at which the winding number is "
           "computed.\n\n"
           "Returns\n"
           "-------\n"
           "int\n"
           "    Winding number contribuiton\n",
           py::arg("v"))
      .def(py::pickle(
          [](const Circle& c) { return py::make_tuple(c.center, c.radius); },
          [](py::tuple t) {
            return Circle(t[0].cast<Vertex>(), t[1].cast<double>());
          }));
  return circ;
}

template <class T>
void init_BindEdgeIndersection(auto& c) {
  c.def(
      "intersect",
      [](const T& self, std::variant<Segment, Arc, Circle> edge) {
        return std::visit([&self](const auto& e) { return self.intersect(e); },
                          edge);
      },
      "Computes the intersections with a Segment, Arc, or Circle.\n\n"
      "Parameters\n"
      "----------\n"
      "edge : Segment | Arc | Circle\n"
      "    Edge with which to compute the intersections.\n\n"
      "Returns\n"
      "-------\n"
      "EdgeIntersection\n"
      "    The intersections with the other provided edge.\n",
      py::arg("edge"));
}

void init_Wire(py::module& m) {
  py::class_<Wire>(m, "Wire",
                   "Represents an enclosed loop formed by one or more Edges "
                   "(Segment, Arc, or Circle).")
      .def(py::init<const std::vector<Edge>&>(),
           "Constructs a Wire from a list of Segments, Arcs, or a Circle.\n\n"
           "The starting point of the list of edges must be equal to the end "
           "point of the last edge. Since a Circle is an edge which is already "
           "encoled, a Wire is either made of one Circle and no other edges, "
           "or it has no Circles present.\n\n"
           "Parameters\n"
           "----------\n"
           "edges : list[Sigment | Arc | Circle]\n"
           "    Edges that make up the Wire.\n",
           py::arg("edges"))
      .def_property_readonly("area", &Wire::area, "Area encolsed by the Wire.")
      .def_property_readonly("bounding_box", &Wire::bounding_box,
                             "BoundingBox of the Wire.")
      .def_property_readonly("edges", &Wire::edges,
                             "List of Edges which make the Wire.")
      .def("get_all_vertices", &Wire::get_all_vertices,
           "Computes the list of all Vertices in the Wire.\n\n"
           "Returns\n"
           "----------\n"
           "list[Vertex]\n"
           "    Vertices in the Wire.\n")
      .def("locate_vertex", &Wire::locate_vertex,
           "Computes the VertexLocation of the provided Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex to locate relative to the Wire.\n\n"
           "Returns\n"
           "-------\n"
           "VertexLocation\n"
           "    Location of the Vertex.\n",
           py::arg("v"))
      .def("locate_ray", &Wire::locate_ray,
           "Computes the VertexLocation of the provided Ray.\n\n"
           "Can only return a value of VertexLocation.Inside or "
           "VertexLocation.Outside.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray to locate relative to the Wire.\n\n"
           "Returns\n"
           "-------\n"
           "VertexLocation\n"
           "    Location of the Ray, either Inside or Outside.\n",
           py::arg("r"))
      .def("intersects", &Wire::intersects,
           "Indicates if another Wire intersects or touches this Wire.\n\n"
           "Parameters\n"
           "----------\n"
           "w : Wire\n"
           "    Other Wire.\n\n"
           "Returns\n"
           "-------\n"
           "bool\n"
           "    True if the Wires intersect or touch, False otherwise.\n",
           py::arg("w"))
      .def("intersects_not_tangent", &Wire::intersects_not_tangent,
           "Indicates if another Wire intersects or touches this Wire, without "
           "being a tangential or single vertex intersection.\n\n"
           "Parameters\n"
           "----------\n"
           "w : Wire\n"
           "    Other Wire.\n\n"
           "Returns\n"
           "-------\n"
           "bool\n"
           "    True if the Wires intersect without a tangent, False "
           "otherwise.\n",
           py::arg("w"))
      .def("first_ray_intersection", &Wire::first_ray_intersection,
           "Finds the distance from the Ray origin to an intersection with the "
           "Wire.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray with which to compute the distance.\n\n"
           "Returns\n"
           "-------\n"
           "float | None\n"
           "    Distance to intersection with the Wire, or None if there is no "
           "intersection.\n",
           py::arg("r"))
      .def("get_all_ray_intersections", &Wire::get_all_ray_intersections,
           "Finds the distance from the Ray origin to all intersections with "
           "the Wire.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray with which to compute the distances.\n\n"
           "Returns\n"
           "-------\n"
           "list[float]\n"
           "    Distance to intersections with the Wire.\n",
           py::arg("r"))
      .def("translate", &Wire::translate,
           "Translates the entire Wire according to a provided Vertex "
           "vector.\n\n"
           "Parameters\n"
           "----------\n"
           "t : Vertex\n"
           "    Vector by which to translate the Wire.\n",
           py::arg("t"))
      .def(py::pickle(
          [](const Wire& w) { return py::make_tuple(w.edges()); },
          [](py::tuple t) { return Wire(t[0].cast<std::vector<Edge>>()); }));
}

void init_Face(py::module& m) {
  py::class_<Face>(m, "Face")
      .def(py::init<const Wire&, std::optional<Wire>>(),
           "Creates a Face from an outer Wire, and an optional inner Wire.\n\n"
           "Parameters\n"
           "----------\n"
           "outer_wire : Wire\n"
           "    Wire describing the outer surface of the Face.\n"
           "inner_wire : Wire | None\n"
           "    Wire describing the surface of a potential hole inside the "
           "Face. "
           "Default value is None.\n",
           py::arg("outer_wire"), py::arg("inner_wire") = std::nullopt)
      .def_property_readonly("outer_wire", &Face::outer_wire,
                             "Outer Wire of the Face.")
      .def_property_readonly("inner_wire", &Face::inner_wire,
                             "Inner Wire of the hole in the Face.")
      .def_property_readonly("area", &Face::area, "Area encolsed by the Face.")
      .def_property_readonly("bounding_box", &Face::bounding_box,
                             "BoundingBox of the Face.")
      .def("locate_vertex", &Face::locate_vertex,
           "Computes the VertexLocation of the provided Vertex.\n\n"
           "Parameters\n"
           "----------\n"
           "v : Vertex\n"
           "    Vertex to locate relative to the Face.\n\n"
           "Returns\n"
           "-------\n"
           "VertexLocation\n"
           "    Location of the Vertex.\n",
           py::arg("v"))
      .def("locate_ray", &Face::locate_ray,
           "Computes the VertexLocation of the provided Ray.\n\n"
           "Can only return a value of VertexLocation.Inside or "
           "VertexLocation.Outside.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray to locate relative to the Face.\n\n"
           "Returns\n"
           "-------\n"
           "VertexLocation\n"
           "    Location of the Ray, either Inside or Outside.\n",
           py::arg("r"))
      .def("first_ray_intersection", &Face::first_ray_intersection,
           "Finds the distance from the Ray origin to an intersection with the "
           "Face.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray with which to compute the distance.\n\n"
           "Returns\n"
           "-------\n"
           "float | None\n"
           "    Distance to intersection with the Wire, or None if there is no "
           "intersection.\n",
           py::arg("r"))
      .def("translate", &Face::translate,
           "Translates the entire Face according to a provided Vertex "
           "vector.\n\n"
           "Parameters\n"
           "----------\n"
           "t : Vertex\n"
           "    Vector by which to translate the Face.\n",
           py::arg("t"))
      .def(py::pickle(
          [](const Face& f) {
            return py::make_tuple(f.outer_wire(), f.inner_wire());
          },
          [](py::tuple t) {
            return Face(t[0].cast<Wire>(), t[1].cast<std::optional<Wire>>());
          }));
}

void init_SVGStyle(py::module& m) {
  py::class_<SVGStyle>(m, "SVGStyle",
                       "Style parameters for drawing elements to an SVG file.")
      .def(py::init<>())
      .def_readwrite("fill", &SVGStyle::fill, "Color to fill the object.")
      .def_readwrite("stroke", &SVGStyle::stroke,
                     "Color of the outline of the object.")
      .def_readwrite("stroke_width", &SVGStyle::stroke_width,
                     "Width of the outline of the object.")
      .def(py::pickle(
          [](const SVGStyle& s) {
            return py::make_tuple(s.fill, s.stroke, s.stroke_width);
          },
          [](py::tuple t) {
            SVGStyle out;
            out.fill = t[0].cast<std::optional<std::string>>();
            out.stroke = t[1].cast<std::optional<std::string>>();
            out.stroke_width = t[2].cast<std::optional<double>>();
            return out;
          }));
}

void init_SVGExporter(py::module& m) {
  py::class_<SVGExporter>(m, "SVGExporter",
                          "Draws Edges, Wires, and Frames to an SVG file.")
      .def(py::init<>(), "Creates an SVGExporter.\n")
      .def_property(
          "default_style",
          [](const SVGExporter& self) { return self.default_style(); },
          [](SVGExporter& self, const SVGStyle& style) {
            self.default_style() = style;
          },
          "Default SVGStyle used to draw objects when no style is provided.")
      .def_property(
          "background_color",
          [](const SVGExporter& self) { return self.background_color(); },
          [](SVGExporter& self, const std::string& bgc) {
            self.background_color() = bgc;
          },
          "Color of the background when the SVG is drawn.")
      .def_property_readonly("size", &SVGExporter::size,
                             "Number of components which have been added.")
      .def("clear", &SVGExporter::clear,
           "Removes all components to be drawn.\n")
      .def("add_component",
           py::overload_cast<const Edge&, std::optional<SVGStyle>>(
               &SVGExporter::add_component),
           "Adds an Edge (Segment, Arc, or Circle) to be drawn to the SVG.\n\n"
           "Parameters\n"
           "----------\n"
           "edge : Segment | Arc | Circle\n"
           "    Edge to be drawn.\n"
           "style : SVGStyle | None\n"
           "    Style used to draw the Edge. Default is None.\n",
           py::arg("edge"), py::arg("style") = std::nullopt)
      .def("add_component",
           py::overload_cast<const Wire&, std::optional<SVGStyle>>(
               &SVGExporter::add_component),
           "Adds a Wire to be drawn to the SVG.\n\n"
           "Parameters\n"
           "----------\n"
           "wire : Wire\n"
           "    Wire to be drawn.\n"
           "style : SVGStyle | None\n"
           "    Style used to draw the Wire. Default is None.\n",
           py::arg("wire"), py::arg("style") = std::nullopt)
      .def("add_component",
           py::overload_cast<const Face&, std::optional<SVGStyle>>(
               &SVGExporter::add_component),
           "Adds a Face to be drawn to the SVG.\n\n"
           "Parameters\n"
           "----------\n"
           "face : Face\n"
           "    Face to be drawn.\n"
           "style : SVGStyle | None\n"
           "    Style used to draw the Face. Default is None.\n",
           py::arg("face"), py::arg("style") = std::nullopt)
      .def("write_to_file", &SVGExporter::write_to_file,
           "Writes the SVG image to file.\n\n"
           "Parameters\n"
           "----------\n"
           "fname : str\n"
           "    Name of the file.\n\n"
           "Raises\n"
           "------\n"
           "ScarabeeException\n"
           "    If size is zero (i.e. nothing to draw).\n",
           py::arg("fname"));
}

void init_SourceRegion(py::module& m) {
  py::class_<SourceRegion, std::shared_ptr<SourceRegion>>(
      m, "SourceRegion",
      "A Single source region (flat or linear) for use in "
      "MOC, CP, or IC calculations.")
      .def(py::init<const Face&, const std::shared_ptr<scarabee::CrossSection>&,
                    std::uint32_t>(),
           "Creates a SoureRegion from a Face and CrossSection.\n\n"
           "Parameters\n"
           "----------\n"
           "f : Face\n"
           "    Face defining the geometric section of the source region.\n"
           "xs : CrossSection\n"
           "    CrossSection instance in the source region.\n",
           "user_id : int\n"
           "    User specified ID. Default value is 0.\n",
           py::arg("f"), py::arg("xs"), py::arg("user_id") = 0)
      .def_property(
          "user_id", [](const SourceRegion& self) { return self.user_id(); },
          [](SourceRegion& self, std::uint32_t uid) { self.user_id() = uid; },
          "User specified ID.")
      .def_property_readonly("id", &SourceRegion::id,
                             "ID of the source region.")
      .def_property_readonly("xs",
                             py::overload_cast<>(&SourceRegion::xs, py::const_),
                             "CrossSection instance in the source region.")
      .def_property_readonly(
          "face", py::overload_cast<>(&SourceRegion::face, py::const_),
          "Face of the source region.")
      .def_property_readonly("area", &SourceRegion::area,
                             "Area of the source region.")
      .def(
          "inside", &SourceRegion::inside,
          "Determines if a Ray is inside the SourceRegion.\n\n"
          "Parameters\n"
          "----------\n"
          "r : Ray\n"
          "    Ray to examine.\n\n"
          "Returns\n"
          "-------\n"
          "bool\n"
          "    True if the Ray is inside the source region, False otherwise.\n",
          py::arg("r"))
      .def("distance", &SourceRegion::distance,
           "Computes the distance a Ray must travel before intersecting the "
           "SourceRegion.\n\n"
           "Parameters\n"
           "----------\n"
           "r : Ray\n"
           "    Ray to examine.\n\n"
           "Returns\n"
           "-------\n"
           "float\n"
           "    Distance to the first intersection (could be an exit or "
           "entry).\n",
           py::arg("r"))
      .def("clone", &SourceRegion::clone,
           "Makes a clone of the current SourceRegion holding the same "
           "CrossSection object.\n\n"
           "Both the original and the new SourceRegions will hold references "
           "to the same CrossSection object.\n\n"
           "Returns\n"
           "-------\n"
           "SourceRegion\n")
      .def("__iadd__",
           [](SourceRegion& self, const Vertex& t) {
             self.face().translate(t);
             return self;
           })
      .def("__isub__",
           [](SourceRegion& self, const Vertex& t) {
             self.face().translate(-t);
             return self;
           })
      .def(py::pickle(
          [](const SourceRegion& s) {
            return py::make_tuple(s.face(), s.xs(), s.user_id(), s.id());
          },
          [](py::tuple t) {
            Face face = t[0].cast<Face>();
            std::shared_ptr<scarabee::CrossSection> xs =
                t[1].cast<std::shared_ptr<scarabee::CrossSection>>();
            std::uint32_t user_id = t[2].cast<std::uint32_t>();
            std::uint32_t id = t[3].cast<std::uint32_t>();
            return std::make_shared<SourceRegion>(face, xs, user_id, id);
          }));
}

void init_Geometry(py::module& m) {
  py::enum_<Geometry::Type>(m, "GeometryType")
      .value("Rectangular", Geometry::Type::Rectangular)
      .value("RightTriangular", Geometry::Type::RightTriangular)
      .value("Hexagonal", Geometry::Type::Hexagonal);

  py::class_<Geometry, std::shared_ptr<Geometry>>(
      m, "Geometry", "Holds all SourceRegion instances for a MOC problem.")
      .def(py::init<std::vector<std::shared_ptr<SourceRegion>>, Geometry::Type,
                    const std::vector<double>&, const std::vector<double>&>(),
           "Creates a Geometry instance for MOC problems.\n\n"
           "Parameters\n"
           "----------\n"
           "source_regions : list[SourceRegion]\n"
           "    SourceRegion instances for the problem.\n"
           "type : GeometryType\n"
           "    Indicates the format of the geometry (Rectangular, "
           "RightTriangular, or Hexagonal).\n"
           "x_bounds : list[float]\n"
           "    Bounaries along x-axis for the region search mesh.\n"
           "y_bounds : list[float]\n"
           "    Bounaries along y-axis for the region search mesh.\n\n",
           py::arg("source_regions"), py::arg("type"), py::arg("x_bounds"),
           py::arg("y_bounds"))
      .def_property_readonly(
          "size", &Geometry::size,
          "Number of SourceRegion instances in the geometry.")
      .def_property_readonly("type", &Geometry::type, "Type of geometry.")
      .def_property_readonly("nx", &Geometry::nx,
                             "Number of bins along x for the search mesh.")
      .def_property_readonly("ny", &Geometry::ny,
                             "Number of bins along y for the search mesh.")
      .def_property_readonly("area", &Geometry::area,
                             "Sum of the area of all source regions.")
      .def_property_readonly("bounding_box", &Geometry::bounding_box,
                             "BoundingBox for the entire geometry.")
      .def("locate_ray", &Geometry::locate_ray,
           "Finds the index of the SourceRegion which contains the Ray.\n\n"
           "Paramters\n"
           "---------\n"
           "r : Ray\n"
           "    Ray to localize in the geometry.\n"
           "Returns\n"
           "-------\n"
           "int | None\n"
           "    The index of the SourceRegion if the Ray can be located, None "
           "otherwise.\n",
           py::arg("r"))
      .def(
          "trace_ray", &Geometry::trace_ray,
          "Follows a Ray through the geometry, computing all intersections.\n\n"
          "The intersections are provided as a list of distance - index "
          "tuples. The index is the index of the SourceRegion in the geometry; "
          "the very first index can be None if the Ray does not start in the "
          "geometry. Otherwise, no other source region index should be "
          "None.\n\n"
          "Paramters\n"
          "---------\n"
          "r : Ray\n"
          "    Ray to trace through the geometry.\n\n"
          "Returns\n"
          "-------\n"
          "list[tuple[float, int | None]]\n"
          "    List of all distance - source region index pairs.\n",
          py::arg("r"))
      .def(
          "__getitem__",
          [](Geometry& self, std::size_t i) -> std::shared_ptr<SourceRegion> {
            if (i >= self.size()) {
              auto mssg = "Index " + std::to_string(i) + " is out of range.";
              spdlog::error(mssg);
              throw scarabee::ScarabeeException(mssg);
            }
            return self[i];
          },
          "Retrieves the SourceRegion at the provided index.\n\n"
          "Paramters\n"
          "---------\n"
          "i : int\n"
          "    Index to the SourceRegion.\n\n"
          "Returns\n"
          "-------\n"
          "SourceRegion\n"
          "    SourceRegion at index i.\n",
          py::arg("i"))
      .def(
          "plot",
#ifndef SCARABEE_ON_RTD
          [](const Geometry& g) {
            ImApp::App guiplotter(1920, 1080, "Scarabee Geometry Plotter");
            guiplotter.io().IniFilename = "scarabee_geo_plotter.ini";
            guiplotter.enable_docking();
            guiplotter.push_layer(std::make_unique<Plotter>(&g));
            guiplotter.run();
          },
#else
          [](const Geometry& /*g*/) {
            const auto mssg = "Not built with plotting capabilities.";
            spdlog::error(mssg);
            throw ScarabeeException(mssg);
          },
#endif
          "Opens the graphical geometry plotting window.")
      .def(py::pickle(
          [](const Geometry& g) {
            return py::make_tuple(g.source_regions(), g.type(), g.x_bounds(),
                                  g.y_bounds());
          },
          [](py::tuple t) {
            std::vector<std::shared_ptr<SourceRegion>> sr =
                t[0].cast<std::vector<std::shared_ptr<SourceRegion>>>();
            Geometry::Type type = t[1].cast<Geometry::Type>();
            std::vector<double> x_bounds = t[2].cast<std::vector<double>>();
            std::vector<double> y_bounds = t[3].cast<std::vector<double>>();
            return std::make_shared<Geometry>(sr, type, x_bounds, y_bounds);
          }));
}

void init_Geo(py::module& m) {
  init_VertexLocation(m);
  init_Vertex(m);
  init_Directn(m);
  init_Ray(m);
  init_BoundingBox(m);
  init_EdgeIntersectionType(m);
  init_EdgeIntersection(m);
  auto seg = init_Segment(m);
  auto arc = init_Arc(m);
  auto circ = init_Circle(m);
  init_BindEdgeIndersection<Segment>(seg);
  init_BindEdgeIndersection<Arc>(arc);
  init_BindEdgeIndersection<Circle>(circ);
  init_Wire(m);
  init_Face(m);
  init_SVGStyle(m);
  init_SVGExporter(m);
  init_SourceRegion(m);
  init_Geometry(m);

  m.def("face_intersection", &face_intersection,
        "Computes the intersection of two Faces, and returns a list of "
        "resulting Faces.\n\n"
        "Parameters\n"
        "----------\n"
        "f1 : Face\n"
        "    First Face.\n"
        "f2 : Face\n"
        "    Second Face.\n\n"
        "Returns\n"
        "-------\n"
        "list[Face]\n"
        "    Faces which result from the intersection of f1 and f2.\n");
  m.def("face_union", &face_union,
        "Computes the union of two Faces, and returns a list of "
        "resulting Faces.\n\n"
        "Parameters\n"
        "----------\n"
        "f1 : Face\n"
        "    First Face.\n"
        "f2 : Face\n"
        "    Second Face.\n\n"
        "Returns\n"
        "-------\n"
        "list[Face]\n"
        "    Faces which result from the union of f1 and f2.\n");
}
