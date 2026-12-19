#ifndef SCARABEE_GEO_FACE_H
#define SCARABEE_GEO_FACE_H

#include <geo/wire.hpp>
#include <utils/logging.hpp>
#include <utils/scarabee_exception.hpp>

#include <optional>

namespace scarabee::geo {

class Face {
 public:
  Face(const Wire& outer_wire, std::optional<Wire> inner_wire = std::nullopt)
      : outer_wire_(outer_wire), inner_wire_(inner_wire), area_(0.) {
    if (inner_wire_) {
      // If there is an inner wire, make sure it doesn't cross over (i.e.
      // intersect) the outer wire
      if (inner_wire_->intersects_not_tangent(outer_wire_)) {
        const auto mssg = "Invalid Face. Inner Wire intersects the outer Wire.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }

      // Make sure the inner wire is inside the outer wire
      if (inner_wire_->edges().size() == 1) {
        // We have a Circle for an inner edge. It suffices to make sure the
        // center is in the outer wire.
        const Circle& circ = std::get<Circle>(inner_wire_->edges().front());
        if (outer_wire_.locate_vertex(circ.center) != VertexLocation::Inside) {
          const auto mssg =
              "Invalid Face. Inner Wire is not inside outer Wire.";
          spdlog::error(mssg);
          throw ScarabeeException(mssg);
        }
      } else {
        // Set of Segment/Arc edges. Must check all points. We only look at
        // start points, as the wire is continuous !
        auto get_start = [](const Edge& e) -> Vertex {
          if (std::holds_alternative<Segment>(e)) {
            return std::get<Segment>(e).start;
          } else {
            return std::get<Arc>(e).start();
          }
        };
        for (const auto& edge : inner_wire_->edges()) {
          const Vertex v = std::visit(get_start, edge);
          const auto loc_v = outer_wire_.locate_vertex(v);
          if (loc_v == VertexLocation::Outside) {
            const auto mssg =
                "Invalid Face. Inner Wire is not inside outer Wire.";
            spdlog::error(mssg);
            throw ScarabeeException(mssg);
          }
        }
      }
    }

    // Compute area of face
    area_ = outer_wire_.area();
    if (inner_wire_.has_value()) area_ -= inner_wire_->area();
  }

  const Wire& outer_wire() const { return outer_wire_; }
  const std::optional<Wire>& inner_wire() const { return inner_wire_; }
  // const BoundingBox& bounding_box() const { return
  // outer_wire_.bounding_box(); }
  BoundingBox bounding_box() const { return outer_wire_.bounding_box(); }
  double area() const { return area_; }

  VertexLocation locate_vertex(const Vertex& v) const {
    const auto outer_loc = outer_wire_.locate_vertex(v);

    if (inner_wire_.has_value() == false) return outer_loc;

    const auto inner_loc = inner_wire_->locate_vertex(v);

    if (outer_loc == VertexLocation::Outside) return VertexLocation::Outside;

    if (outer_loc == VertexLocation::Boundary ||
        inner_loc == VertexLocation::Boundary)
      return VertexLocation::Boundary;

    // At this point, we know outer_loc = VertexLocation::Inside.
    // Therefore, if we are Inside the inner wire (in hole) we are outside.
    if (inner_loc == VertexLocation::Inside) return VertexLocation::Outside;

    return VertexLocation::Inside;
  }

  /*
  std::optional<double> first_ray_intersection(const Ray& ray) const {
    if (this->inner_wire().has_value() == false)
      return this->outer_wire().first_ray_intersection(ray);

    auto outer_intersections =
        this->outer_wire().get_all_ray_intersections(ray);
    auto inner_intersections =
        this->inner_wire()->get_all_ray_intersections(ray);

    // Merge all intersection parameters.
    std::vector<double> intersections;
    intersections.reserve(outer_intersections.size() +
                          inner_intersections.size());

    intersections.insert(intersections.end(), outer_intersections.begin(),
                         outer_intersections.end());
    intersections.insert(intersections.end(), inner_intersections.begin(),
                         inner_intersections.end());

    std::sort(intersections.begin(), intersections.end());

    // Remove duplicate intersections.
    intersections.erase(std::unique(intersections.begin(), intersections.end(),
                                    [](double a, double b) {
                                      return std::abs(a - b) <=
  ABSOLUTE_TOLERANCE;
                                    }),
                        intersections.end());

    if (intersections.empty()) return std::nullopt;

    // Classify the initial interval.
    double previous_t = 0.;
    VertexLocation previous_location = VertexLocation::Boundary;

    for (std::size_t i = 0; i <= intersections.size(); ++i) {
      const double next_t = (i < intersections.size())
                                ? intersections[i]
                                : intersections.back() + 1.;

      if (next_t - previous_t <= ABSOLUTE_TOLERANCE) {
        previous_t = next_t;
        continue;
      }

      const double sample_t = 0.5 * (previous_t + next_t);
      const auto location = this->locate_vertex(ray.point_at(sample_t));

      if (location != VertexLocation::Boundary) {
        if (previous_location != VertexLocation::Boundary &&
            location != previous_location) {
          return previous_t;
        }

        previous_location = location;
      }

      previous_t = next_t;
    }

    return std::nullopt;
  }
  */

  std::optional<double> first_ray_intersection(const Ray& ray) const {
    if (!this->inner_wire().has_value())
      return this->outer_wire().first_ray_intersection(ray);

    auto outer_intersections =
        this->outer_wire().get_all_ray_intersections(ray);
    auto inner_intersections =
        this->inner_wire()->get_all_ray_intersections(ray);

    // Merge all intersection parameters.
    std::vector<double> intersections;
    intersections.reserve(outer_intersections.size() +
                          inner_intersections.size());

    intersections.insert(intersections.end(), outer_intersections.begin(),
                         outer_intersections.end());
    intersections.insert(intersections.end(), inner_intersections.begin(),
                         inner_intersections.end());

    // Keep only intersections on the forward ray.
    intersections.erase(
        std::remove_if(intersections.begin(), intersections.end(),
                       [](double t) { return t < -ABSOLUTE_TOLERANCE; }),
        intersections.end());

    // Clamp intersections close to the origin to zero.
    for (double& t : intersections) {
      if (t < 0.) t = 0.;
    }

    std::sort(intersections.begin(), intersections.end());

    // Remove duplicate intersections.
    intersections.erase(std::unique(intersections.begin(), intersections.end(),
                                    [](double a, double b) {
                                      return std::abs(a - b) <=
                                             ABSOLUTE_TOLERANCE;
                                    }),
                        intersections.end());

    if (intersections.empty()) return std::nullopt;

    // Track the last non-boundary location and the beginning of any
    // intervening boundary interval.
    std::optional<VertexLocation> previous_location;
    std::optional<double> boundary_start;

    // Examine the intervals between consecutive intersections.
    // The final interval extends beyond the last intersection.
    for (std::size_t i = 0; i <= intersections.size(); ++i) {
      const double t_start = (i == 0) ? 0. : intersections[i - 1];

      const double t_end = (i < intersections.size())
                               ? intersections[i]
                               : intersections.back() + 1.;

      if (t_end - t_start <= ABSOLUTE_TOLERANCE) continue;

      const double t_sample = 0.5 * (t_start + t_end);
      const auto location = this->locate_vertex(ray.point_at(t_sample));

      if (location == VertexLocation::Boundary) {
        // Remember where the ray first encountered this boundary interval.
        if (previous_location.has_value() && !boundary_start.has_value()) {
          boundary_start = t_start;
        }
        continue;
      }

      if (previous_location.has_value()) {
        if (location != *previous_location) {
          // A genuine transition occurred.
          return boundary_start.value_or(t_start);
        }

        // Same location on both sides: tangency or irrelevant overlap.
        boundary_start.reset();
      }

      previous_location = location;
    }

    return std::nullopt;
  }

  VertexLocation locate_ray(const Ray& ray) const {
    // If we are outside the bounding box, we are surely outside the face.
    if (this->bounding_box().locate_ray(ray) == VertexLocation::Outside) {
      return VertexLocation::Outside;
    }

    const VertexLocation origin_location = this->locate_vertex(ray.origin);

    if (origin_location != VertexLocation::Boundary) return origin_location;

    auto intersections = this->outer_wire().get_all_ray_intersections(ray);

    if (this->inner_wire().has_value()) {
      auto inner_intersections =
          this->inner_wire()->get_all_ray_intersections(ray);

      intersections.insert(intersections.end(), inner_intersections.begin(),
                           inner_intersections.end());
    }

    return details::locate_ray_from_intersections(
        ray, std::move(intersections),
        [this](const Vertex& p) { return this->locate_vertex(p); });
  }

  void translate(const Vertex& t) {
    this->outer_wire_.translate(t);
    if (this->inner_wire_) {
      this->inner_wire_->translate(t);
    }
  }

 private:
  Wire outer_wire_;
  std::optional<Wire> inner_wire_;
  double area_;
};

}  // namespace scarabee::geo

#endif
