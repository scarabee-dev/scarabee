#ifndef SCARABEE_GEO_EDGE_H
#define SCARABEE_GEO_EDGE_H

#include <geo/bounding_box.hpp>
#include <geo/constants.hpp>
#include <geo/ray.hpp>
#include <geo/vertex.hpp>
#include <utils/logging.hpp>
#include <utils/scarabee_exception.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <ostream>
#include <utility>
#include <variant>
#include <vector>

namespace scarabee::geo {

enum class EdgeIntersectionType { None, Points, Overlap };

inline std::ostream& operator<<(std::ostream& s, EdgeIntersectionType t) {
  switch (t) {
    case EdgeIntersectionType::None:
      s << "EdgeIntersectionType::None";
      break;
    case EdgeIntersectionType::Points:
      s << "EdgeIntersectionType::Points";
      break;
    case EdgeIntersectionType::Overlap:
      s << "EdgeIntersectionType::Overlap";
      break;
  }

  return s;
}

// clang-format off
/*
 * Result of an edge-edge intersection.
 *
 * | type   | Meaning                         | contents of points                 |
 * |--------|---------------------------------|------------------------------------|
 * | None   | No intersection                 | Empty                              |
 * | Points | One or more isolated points     | The intersection point(s)          |
 * | Overlap| A shared, nonzero-length portion| Endpoints of the shared portion,   |
 * |        |                                 | if it has finite endpoints         | 
 *
 * Thus, coincident circles have type == Overlap and an empty points vector:
 * their entire circumferences are shared and there are no finite endpoints.
 * A coincident arc/circle pair has type == Overlap and contains the arc's
 * endpoints. For overlapping segments or arcs, points contains the endpoint
 * coordinates of the common portion(s).
 */
// clang-format on

struct EdgeIntersection {
  EdgeIntersectionType type = EdgeIntersectionType::None;
  std::vector<Vertex> points;

  void add_point(const Vertex& p) {
    for (const auto& q : points) {
      if ((p - q).norm() <= ABSOLUTE_TOLERANCE) return;
    }
    points.push_back(p);
    if (type == EdgeIntersectionType::None) type = EdgeIntersectionType::Points;
  }

  bool intersects_or_overlaps() const {
    return type != EdgeIntersectionType::None;
  }
};

namespace details {

inline double normalize_angle(double angle) {
  angle = std::fmod(angle, TWO_PI);
  return angle < 0.0 ? angle + TWO_PI : angle;
}

/*
inline bool angle_in_sweep(double phi, double phi_start, double phi_end) {
  const double start = normalize_angle(phi_start);
  const double end = normalize_angle(phi_end);
  const double angle = normalize_angle(phi);
  const double sweep = normalize_angle(end - start);
  const double offset = normalize_angle(angle - start);

  if (std::abs(phi_end - phi_start) >= TWO_PI - ANGLULAR_TOLERANCE) return true;
  return offset <= sweep + ANGLULAR_TOLERANCE;
}
*/

/*
inline bool angle_in_sweep(double phi, double phi_start, double phi_end,
                           bool clockwise = false) {
  const double start = normalize_angle(phi_start);
  const double end = normalize_angle(phi_end);
  const double angle = normalize_angle(phi);

  // A sweep spanning a full revolution contains every angle.
  if (std::abs(phi_end - phi_start) >= TWO_PI - ANGULAR_TOLERANCE) {
    return true;
  }

  double sweep;
  double offset;

  if (clockwise) {
    sweep = normalize_angle(start - end);
    offset = normalize_angle(start - angle);
  } else {
    sweep = normalize_angle(end - start);
    offset = normalize_angle(angle - start);
  }

  return offset <= sweep + ANGULAR_TOLERANCE;
}
*/

inline bool angle_in_sweep(double phi, double phi_start, double phi_end) {
  constexpr double two_pi = 2.0 * std::numbers::pi;

  auto normalize = [](double angle) {
    constexpr double two_pi = 2.0 * std::numbers::pi;
    angle = std::fmod(angle, two_pi);
    return angle < 0.0 ? angle + two_pi : angle;
  };

  const double sweep = phi_end - phi_start;

  if (std::abs(sweep) >= two_pi - ANGULAR_TOLERANCE) return true;

  const double offset =
      sweep > 0.0 ? normalize(phi - phi_start) : normalize(phi_start - phi);

  return offset <= std::abs(sweep) + ANGULAR_TOLERANCE;
}

inline bool same_circle(const Vertex& c1, double r1, const Vertex& c2,
                        double r2) {
  return (c1 - c2).norm() <= ABSOLUTE_TOLERANCE &&
         std::abs(r1 - r2) <= ABSOLUTE_TOLERANCE;
}

// Intersections of the complete circumferences of two circles.
inline EdgeIntersection circle_circle_intersection(const Vertex& c1, double r1,
                                                   const Vertex& c2,
                                                   double r2) {
  EdgeIntersection result;
  const Vertex delta = c2 - c1;
  const double d = delta.norm();

  if (same_circle(c1, r1, c2, r2)) {
    result.type = EdgeIntersectionType::Overlap;
    return result;
  }

  if (d <= ABSOLUTE_TOLERANCE) return result;  // Concentric, unequal circles.
  if (d > r1 + r2 + ABSOLUTE_TOLERANCE) return result;
  if (d < std::abs(r1 - r2) - ABSOLUTE_TOLERANCE) return result;

  const double a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d);
  double h2 = r1 * r1 - a * a;
  const double h2_tol =
      RELATIVE_TOLERANCE * (2.0 * std::max(r1, r2) + ABSOLUTE_TOLERANCE);

  if (h2 < -h2_tol) return result;
  if (h2 < 0.0) h2 = 0.0;

  const Vertex unit = delta / d;
  const Vertex base = c1 + a * unit;

  if (h2 <= h2_tol) {
    result.add_point(base);
    return result;
  }

  const double h = std::sqrt(h2);
  const Vertex perpendicular(-unit.y, unit.x);
  result.add_point(base + h * perpendicular);
  result.add_point(base - h * perpendicular);
  return result;
}

// Intersections of a finite segment with a complete circle circumference.
inline EdgeIntersection segment_circle_intersection(const Vertex& start,
                                                    const Vertex& end,
                                                    const Vertex& center,
                                                    double radius) {
  EdgeIntersection result;
  const Vertex d = end - start;
  const Vertex f = start - center;
  const double length = d.norm();
  const double a = d.dot(d);
  const double b = 2.0 * f.dot(d);
  const double c = f.dot(f) - radius * radius;
  const double discriminant = b * b - 4.0 * a * c;

  // The tolerance is a distance; this gives the discriminant a matching
  // scale (length^4).
  const double disc_tol =
      4.0 * a * ABSOLUTE_TOLERANCE * (2.0 * radius + ABSOLUTE_TOLERANCE);
  if (discriminant < -disc_tol) return result;

  const double root = std::sqrt(std::max(0.0, discriminant));
  const double parameter_tol = ABSOLUTE_TOLERANCE / length;
  const double t1 = (-b - root) / (2.0 * a);
  const double t2 = (-b + root) / (2.0 * a);

  auto add_if_on_segment = [&](double t) {
    if (t < -parameter_tol || t > 1.0 + parameter_tol) return;
    t = std::clamp(t, 0.0, 1.0);
    result.add_point(start + t * d);
  };

  add_if_on_segment(t1);
  if (discriminant > disc_tol) add_if_on_segment(t2);
  return result;
}

}  // namespace details

/*
 * Tolerances in contains_vertex() and intersect() are distance tolerances in
 * the same units as the geometry coordinates.
 *
 * All arcs are assumed to be counterclockwise, with phi_end interpreted as
 * the counterclockwise end angle relative to phi_start.
 */

struct Arc;
struct Circle;

struct Segment {
  Vertex start, end;

  // This default constructor is only present because if not, and
  // std::variant<Segment,Arc,Circle> is NOT default constructible, and it won't
  // be useable from Pybind11.
  Segment() : start(0., 0.), end(0., 0.) {}

  Segment(const Vertex& s, const Vertex& e) : start(s), end(e) {
    if (start == end) {
      const auto mssg =
          "Cannot create a Segment that starts and ends at the same point.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }

  double area() const { return 0.5 * this->start.cross(this->end); }

  double length() const { return (end - start).norm(); }

  BoundingBox bounding_box() const {
    return BoundingBox(
        Vertex(std::min(start.x, end.x), std::min(start.y, end.y)),
        Vertex(std::max(start.x, end.x), std::max(start.y, end.y)));
  }

  bool contains_vertex(const Vertex& v) const {
    const Vertex ab = this->end - this->start;
    const Vertex av = v - this->start;
    const double length = ab.norm();

    if (length <= ABSOLUTE_TOLERANCE)
      return (this->start - v).norm() <= ABSOLUTE_TOLERANCE;
    if (std::abs(ab.cross(av)) > RELATIVE_TOLERANCE * length) return false;

    const double projection = av.dot(ab);
    const double length_sq = ab.dot(ab);
    return projection >= -RELATIVE_TOLERANCE * length &&
           projection <= length_sq + RELATIVE_TOLERANCE * length;
  }

  Vertex point_at(double t) const { return start + t * (end - start); }

  double parameter_at(const Vertex& p) const {
    const Vertex d = end - start;
    return (p - start).dot(d) / d.dot(d);
  }

  std::array<std::optional<double>, 2> ray_intersection(const Ray& r) const {
    const Vertex v = end - start;
    const double parallel_tolerance = RELATIVE_TOLERANCE * this->length();

    const double r_dir_cross_v = r.direction.cross(v);

    if (std::abs(r_dir_cross_v) <= parallel_tolerance) {
      // Rays are co-linear, so no intersection
      return {std::nullopt, std::nullopt};
    }

    // If we get here, the rays intersect at some point !
    // Must solve r.origin + t*r.direction = this->start + u*(this->end -
    // this->start)
    const double t = (start - r.origin).cross(v) / r_dir_cross_v;
    const double u = -r.direction.cross(start - r.origin) / r_dir_cross_v;

    if (t < ABSOLUTE_TOLERANCE || u < 0. || u > 1.) {
      // No valid solution
      return {std::nullopt, std::nullopt};
    }

    // One valid solution !
    return {t, std::nullopt};
  }

  Vertex tangent([[maybe_unused]] const Vertex& v) const { return end - start; }

  int horizontal_ray_crossings(const Vertex& p) const {
    const auto& a = this->start;
    const auto& b = this->end;

    if (a.y <= p.y && p.y < b.y) {
      const double t = (p.y - a.y) / (b.y - a.y);
      const double x = a.x + t * (b.x - a.x);
      return x > p.x ? +1 : 0;
    }
    if (b.y <= p.y && p.y < a.y) {
      const double t = (p.y - a.y) / (b.y - a.y);
      const double x = a.x + t * (b.x - a.x);
      return x > p.x ? -1 : 0;
    }
    return 0;
  }

  EdgeIntersection intersect(const Segment& other) const;
  EdgeIntersection intersect(const Arc& other) const;
  EdgeIntersection intersect(const Circle& other) const;
};

/*
struct Arc {
  Vertex center;
  double radius, phi_start, phi_end;

  Arc(const Vertex& c, double r, double phi_s, double phi_e)
      : center(c), radius(r), phi_start(phi_s), phi_end(phi_e) {
    if (radius <= 0.) {
      const auto mssg = "An Arc must have a radius > 0.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
    if (phi_start == phi_end) {
      const auto mssg =
          "An Arc cannot have the same starting and ending angle. Please use "
          "Circle if this is needed.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }

  Vertex start() const {
    return center + radius * Vertex(std::cos(phi_start), std::sin(phi_start));
  }

  Vertex end() const {
    return center + radius * Vertex(std::cos(phi_end), std::sin(phi_end));
  }

  BoundingBox bounding_box() const {
    const Vertex arc_start = this->start();
    const Vertex arc_end = this->end();
    BoundingBox out(Vertex(std::min(arc_start.x, arc_end.x),
                           std::min(arc_start.y, arc_end.y)),
                    Vertex(std::max(arc_start.x, arc_end.x),
                           std::max(arc_start.y, arc_end.y)));

    if (details::angle_in_sweep(0., phi_start, phi_end))
      out.high.x = center.x + radius;
    if (details::angle_in_sweep(0.5 * PI, phi_start, phi_end))
      out.high.y = center.y + radius;
    if (details::angle_in_sweep(PI, phi_start, phi_end))
      out.low.x = center.x - radius;
    if (details::angle_in_sweep(1.5 * PI, phi_start, phi_end))
      out.low.y = center.y - radius;
    return out;
  }

  double area() const {
    double out = 0.;
    out += radius * center.x * (std::sin(phi_end) - std::sin(phi_start));
    out += radius * center.y * (std::cos(phi_start) - std::cos(phi_end));
    out += radius * radius * (phi_end - phi_start);
    return 0.5 * out;
  }

  double length() const { return std::abs(this->radius * this->sweep()); }

  bool contains_vertex(const Vertex& v) const {
    const Vertex r = v - this->center;
    if (std::abs(r.norm() - this->radius) > ABSOLUTE_TOLERANCE) return false;
    const double theta_v =
        std::atan2(v.y - this->center.y, v.x - this->center.x);
    return details::angle_in_sweep(theta_v, this->phi_start, this->phi_end);
  }

  Vertex point_at(double t) const {
    const double phi = phi_start + t * (phi_end - phi_start);
    return center + radius * Vertex(std::cos(phi), std::sin(phi));
  }

  double parameter_at(const Vertex& p) const {
    const double phi = std::atan2(p.y - center.y, p.x - center.x);
    const double offset = details::normalize_angle(phi - phi_start);
    return offset / this->sweep();
  }

  std::array<std::optional<double>, 2> ray_intersection(const Ray& r) const;

  Vertex tangent(const Vertex& v) const {
    const double theta_v =
        std::atan2(v.y - this->center.y, v.x - this->center.x);
    return Vertex(-std::sin(theta_v), std::cos(theta_v));
  }

  int horizontal_ray_crossings(const Vertex& p) const {
    const double dy = p.y - this->center.y;
    const double q = dy / this->radius;
    if (std::abs(q) > 1.0) return 0;

    const double phi1 = std::asin(q);
    const double phi2 = PI - phi1;
    int winding = 0;

    auto check_intersection = [&](double phi) {
      if (!details::angle_in_sweep(phi, this->phi_start, this->phi_end)) return;
      const double x = this->center.x + this->radius * std::cos(phi);
      if (x <= p.x) return;
      const double dy_dphi = this->radius * std::cos(phi);
      if (dy_dphi > 0.0)
        ++winding;
      else if (dy_dphi < 0.0)
        --winding;
    };

    check_intersection(phi1);
    check_intersection(phi2);
    return winding;
  }

  EdgeIntersection intersect(const Segment& other) const {
    return other.intersect(*this);
  }
  EdgeIntersection intersect(const Arc& other) const;
  EdgeIntersection intersect(const Circle& other) const;

 private:
  double sweep() const {
    double swp = details::normalize_angle(phi_end - phi_start);
    if (swp <= ANGLULAR_TOLERANCE) swp = TWO_PI;
    return swp;
  };
};
*/

struct Arc {
  Vertex center;
  double radius;
  double phi_start;
  double phi_end;

  Arc(const Vertex& c, double r, double phi_s, double phi_e)
      : center(c), radius(r), phi_start(phi_s), phi_end(phi_e) {
    if (radius <= 0.) {
      const auto mssg = "An Arc must have a radius > 0.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (phi_start == phi_end) {
      const auto mssg =
          "An Arc cannot have the same starting and ending angle. Please use "
          "Circle if this is needed.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }

  // Signed angular sweep.
  //
  // Positive = counter-clockwise
  // Negative = clockwise
  //
  // A complete revolution is represented by +/- TWO_PI.
  double sweep() const { return phi_end - phi_start; }

  Vertex start() const {
    return center + radius * Vertex(std::cos(phi_start), std::sin(phi_start));
  }

  Vertex end() const {
    return center + radius * Vertex(std::cos(phi_end), std::sin(phi_end));
  }

  BoundingBox bounding_box() const {
    const Vertex arc_start = this->start();
    const Vertex arc_end = this->end();

    BoundingBox out(Vertex(std::min(arc_start.x, arc_end.x),
                           std::min(arc_start.y, arc_end.y)),
                    Vertex(std::max(arc_start.x, arc_end.x),
                           std::max(arc_start.y, arc_end.y)));

    if (this->contains_angle(0.)) out.high.x = center.x + radius;

    if (this->contains_angle(0.5 * PI)) out.high.y = center.y + radius;

    if (this->contains_angle(PI)) out.low.x = center.x - radius;

    if (this->contains_angle(1.5 * PI)) out.low.y = center.y - radius;

    return out;
  }

  double area() const {
    const double swp = this->sweep();

    double out = 0.;
    out += radius * center.x * (std::sin(phi_end) - std::sin(phi_start));
    out += radius * center.y * (std::cos(phi_start) - std::cos(phi_end));
    out += radius * radius * swp;

    return 0.5 * out;
  }

  double length() const { return radius * std::abs(this->sweep()); }

  bool contains_angle(double phi) const {
    const double swp = sweep();

    if (std::abs(swp) >= TWO_PI - ANGULAR_TOLERANCE) return true;

    double offset;

    if (swp > 0.) {
      offset = details::normalize_angle(phi - phi_start);
      return offset <= swp + ANGULAR_TOLERANCE;
    } else {
      offset = details::normalize_angle(phi_start - phi);
      return offset <= -swp + ANGULAR_TOLERANCE;
    }
  }

  bool contains_vertex(const Vertex& v) const {
    const Vertex r = v - center;

    if (std::abs(r.norm() - radius) > ABSOLUTE_TOLERANCE) return false;

    const double theta_v = std::atan2(v.y - center.y, v.x - center.x);

    return details::angle_in_sweep(theta_v, phi_start, phi_end);
  }

  Vertex point_at(double t) const {
    const double phi = phi_start + t * this->sweep();

    return center + radius * Vertex(std::cos(phi), std::sin(phi));
  }

  double parameter_at(const Vertex& p) const {
    const double phi = std::atan2(p.y - center.y, p.x - center.x);
    const double swp = sweep();
    const double offset = swp > 0.0 ? details::normalize_angle(phi - phi_start)
                                    : details::normalize_angle(phi_start - phi);
    return offset / std::abs(swp);
  }

  std::array<std::optional<double>, 2> ray_intersection(const Ray& r) const;

  Vertex tangent(const Vertex& v) const {
    const double phi = std::atan2(v.y - center.y, v.x - center.x);
    const double sign = sweep() > 0.0 ? 1.0 : -1.0;
    return sign * Vertex(-std::sin(phi), std::cos(phi));
  }

  int horizontal_ray_crossings(const Vertex& p) const {
    const double dy = p.y - this->center.y;
    const double q = dy / this->radius;

    if (std::abs(q) > 1.0) return 0;

    const double phi1 = std::asin(q);
    const double phi2 = std::numbers::pi - phi1;

    const double sweep = phi_end - phi_start;

    int winding = 0;

    auto check_intersection = [&](double phi) {
      if (!details::angle_in_sweep(phi, phi_start, phi_end)) return;

      const double x = center.x + radius * std::cos(phi);
      if (x <= p.x) return;

      const double dy_dt = radius * std::cos(phi) * sweep;

      if (dy_dt > 0.0)
        ++winding;
      else if (dy_dt < 0.0)
        --winding;
    };

    check_intersection(phi1);
    check_intersection(phi2);

    return winding;
  }

  Arc reverse() const { return Arc(center, radius, phi_end, phi_start); }

  EdgeIntersection intersect(const Segment& other) const {
    return other.intersect(*this);
  }

  EdgeIntersection intersect(const Arc& other) const;
  EdgeIntersection intersect(const Circle& other) const;
};

struct Circle {
  Vertex center;
  double radius;

  Circle(const Vertex& c, double r) : center(c), radius(r) {
    if (radius <= 0.) {
      const auto mssg = "A Circle must have a radius > 0.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }

  BoundingBox bounding_box() const {
    return BoundingBox(Vertex(center.x - radius, center.y - radius),
                       Vertex(center.x + radius, center.y + radius));
  }

  double area() const { return PI * radius * radius; }

  double length() const { return TWO_PI * radius; }

  bool contains_vertex(const Vertex& v) const {
    const Vertex r = v - this->center;
    return std::abs(r.norm() - this->radius) <= ABSOLUTE_TOLERANCE;
  }

  Vertex point_at(double t) const {
    const double phi = TWO_PI * t;
    return center + radius * Vertex(std::cos(phi), std::sin(phi));
  }

  double parameter_at(const Vertex& p) const {
    const double phi = std::atan2(p.y - center.y, p.x - center.x);
    const double offset = details::normalize_angle(phi);
    return offset / TWO_PI;
  }

  Vertex tangent(const Vertex& v) const {
    return Vertex(-(v.y - center.y), v.x - center.x);
  }

  std::array<std::optional<double>, 2> ray_intersection(const Ray& r) const {
    std::array<std::optional<double>, 2> out{std::nullopt, std::nullopt};
    const Vertex m = r.origin - this->center;

    const double a = r.direction.dot(r.direction);
    const double b = 2. * r.direction.dot(m);
    const double c = m.dot(m) - this->radius * this->radius;
    const double discriminant = b * b - 4. * a * c;

    if (discriminant < 0.) return out;

    const double root = std::sqrt(discriminant);

    const double t1 = (-b - root) / (2. * a);
    const double t2 = (-b + root) / (2. * a);

    if (t1 < ABSOLUTE_TOLERANCE && t2 < ABSOLUTE_TOLERANCE) {
      // Leave out empty
    } else if (t1 < ABSOLUTE_TOLERANCE) {
      out[0] = t2;
    } else if (t2 < ABSOLUTE_TOLERANCE) {
      out[0] = t1;
    } else {
      out[0] = std::min(t1, t2);
      out[1] = std::max(t1, t2);

      // Remove double roots (i.e. root = 0)
      if (t1 == t2) out[1] = std::nullopt;
    }

    return out;
  }

  int horizontal_ray_crossings(const Vertex& p) const {
    const double dy = p.y - this->center.y;
    if (std::abs(dy) >= this->radius) return 0;

    const double dx = std::sqrt(this->radius * this->radius - dy * dy);
    const double x_left = this->center.x - dx;
    const double x_right = this->center.x + dx;
    return (x_right > p.x ? +1 : 0) - (x_left > p.x ? +1 : 0);
  }

  EdgeIntersection intersect(const Segment& other) const {
    return other.intersect(*this);
  }
  EdgeIntersection intersect(const Arc& other) const {
    return other.intersect(*this);
  }
  EdgeIntersection intersect(const Circle& other) const;
};

// Segment-Segment: point intersections, endpoint touches, and collinear
// overlap.
inline EdgeIntersection Segment::intersect(const Segment& other) const {
  EdgeIntersection result;
  const Vertex r = end - start;
  const Vertex s = other.end - other.start;
  const Vertex q = other.start - start;
  const double lr = r.norm();
  const double ls = s.norm();
  const double denominator = r.cross(s);
  const double parallel_tol = RELATIVE_TOLERANCE * std::max(lr, ls);

  if (std::abs(denominator) <= parallel_tol) {
    if (std::abs(q.cross(r)) > RELATIVE_TOLERANCE * lr) return result;

    const double rr = r.dot(r);
    double t0 = q.dot(r) / rr;
    double t1 = (other.end - start).dot(r) / rr;
    if (t0 > t1) std::swap(t0, t1);

    const double t_tol = RELATIVE_TOLERANCE / lr;
    const double lo = std::max(0.0, t0);
    const double hi = std::min(1.0, t1);
    if (hi < lo - t_tol) return result;

    if (hi - lo <= t_tol) {
      const double t = std::clamp(0.5 * (lo + hi), 0.0, 1.0);
      result.add_point(start + t * r);
    } else {
      result.type = EdgeIntersectionType::Overlap;
      result.add_point(start + lo * r);
      result.add_point(start + hi * r);
    }
    return result;
  }

  const double t = q.cross(s) / denominator;
  const double u = q.cross(r) / denominator;
  const double t_tol = RELATIVE_TOLERANCE / lr;
  const double u_tol = RELATIVE_TOLERANCE / ls;

  if (t < -t_tol || t > 1.0 + t_tol || u < -u_tol || u > 1.0 + u_tol)
    return result;

  const double tc = std::clamp(t, 0.0, 1.0);
  const double uc = std::clamp(u, 0.0, 1.0);
  const Vertex p1 = start + tc * r;
  const Vertex p2 = other.start + uc * s;
  result.add_point(0.5 * (p1 + p2));
  return result;
}

// Segment-Arc: intersect the segment with the supporting circle, then filter
// the resulting points by the arc's angular interval.
inline EdgeIntersection Segment::intersect(const Arc& other) const {
  EdgeIntersection tmp_result = details::segment_circle_intersection(
      start, end, other.center, other.radius);
  EdgeIntersection result;
  for (const auto& p : tmp_result.points) {
    if (other.contains_vertex(p)) result.add_point(p);
  }
  return result;
}

// Segment-Circle.
inline EdgeIntersection Segment::intersect(const Circle& other) const {
  return details::segment_circle_intersection(start, end, other.center,
                                              other.radius);
}

// Arc-Arc. If their supporting circles coincide, intersect their angular
// intervals by testing the endpoints of each arc against the other arc.
inline EdgeIntersection Arc::intersect(const Arc& other) const {
  EdgeIntersection tmp_result = details::circle_circle_intersection(
      center, radius, other.center, other.radius);

  if (tmp_result.type == EdgeIntersectionType::Overlap) {
    tmp_result.points.clear();
    if (other.contains_vertex(start())) tmp_result.add_point(start());
    if (other.contains_vertex(end())) tmp_result.add_point(end());
    if (contains_vertex(other.start())) tmp_result.add_point(other.start());
    if (contains_vertex(other.end())) tmp_result.add_point(other.end());

    const bool has_shared_interval =
        tmp_result.points.size() >= 2 &&
        (tmp_result.points.front() - tmp_result.points.back()).norm() >
            ABSOLUTE_TOLERANCE;
    tmp_result.type =
        has_shared_interval
            ? EdgeIntersectionType::Overlap
            : (tmp_result.points.empty() ? EdgeIntersectionType::None
                                         : EdgeIntersectionType::Points);
    return tmp_result;
  }

  EdgeIntersection result;
  for (const auto& p : tmp_result.points) {
    if (this->contains_vertex(p) && other.contains_vertex(p))
      result.add_point(p);
  }
  return result;
}

// Arc-Circle. Coincident supporting circles mean that the whole arc is shared.
inline EdgeIntersection Arc::intersect(const Circle& other) const {
  EdgeIntersection tmp_result = details::circle_circle_intersection(
      center, radius, other.center, other.radius);

  if (tmp_result.type == EdgeIntersectionType::Overlap) {
    tmp_result.points.clear();
    tmp_result.add_point(start());
    tmp_result.add_point(end());
    return tmp_result;
  }

  EdgeIntersection result;
  for (const auto& p : tmp_result.points) {
    if (this->contains_vertex(p)) result.add_point(p);
  }
  return result;
}

// Circle-Circle.
inline EdgeIntersection Circle::intersect(const Circle& other) const {
  return details::circle_circle_intersection(center, radius, other.center,
                                             other.radius);
}

inline std::array<std::optional<double>, 2> Arc::ray_intersection(
    const Ray& r) const {
  const Circle circ(this->center, this->radius);
  const auto circ_intersects = circ.ray_intersection(r);

  std::array<std::optional<double>, 2> out{std::nullopt, std::nullopt};
  std::size_t out_ind = 0;

  for (const auto& t : circ_intersects) {
    if (t.has_value() == false) continue;

    // Check if the intersection is in the arc
    if (this->contains_vertex(r.point_at(*t)) == false) continue;

    out[out_ind++] = *t;
  }

  return out;
}

using Edge = std::variant<Segment, Arc, Circle>;

//==============================================================================
inline EdgeIntersection intersect_edges(const Edge& a, const Edge& b) {
  return std::visit(
      [](const auto& ea, const auto& eb) { return ea.intersect(eb); }, a, b);
}

}  // namespace scarabee::geo

#endif
