#ifndef SCARABEE_GEO_WIRE_H
#define SCARABEE_GEO_WIRE_H

#include <geo/constants.hpp>
#include <geo/edge.hpp>
#include <utils/logging.hpp>
#include <utils/scarabee_exception.hpp>

#include <vector>

namespace scarabee::geo {

namespace details {
template <typename Locate>
VertexLocation locate_ray_from_intersections(const Ray& ray,
                                             std::vector<double> intersections,
                                             Locate&& locate) {
  // Remove intersections behind the ray origin.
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

  // Examine the intervals between consecutive intersections.
  // The final interval extends beyond the last intersection.
  double previous_t = 0.;

  for (std::size_t i = 0; i <= intersections.size(); ++i) {
    const double next_t =
        (i < intersections.size())
            ? intersections[i]
            : previous_t + std::max(1., 2. * ABSOLUTE_TOLERANCE);

    if (next_t - previous_t <= ABSOLUTE_TOLERANCE) {
      previous_t = next_t;
      continue;
    }

    const double sample_t = 0.5 * (previous_t + next_t);
    const VertexLocation location = locate(ray.point_at(sample_t));

    if (location != VertexLocation::Boundary) return location;

    previous_t = next_t;
  }

  const auto mssg = "Unable to determine the location along the ray.";
  spdlog::error(mssg);
  throw ScarabeeException(mssg);
}
}  // namespace details

class Wire {
 public:
  Wire(const std::vector<Edge>& edges) : edges_(edges) {
    this->check_is_valid();
  }

  const std::vector<Edge>& edges() const { return edges_; }

  BoundingBox bounding_box() const { return compute_bounding_box(); }

  double area() const { return this->compute_area(); }

  std::vector<Vertex> get_all_vertices() const {
    // If we are are single circle, no vertices to check
    if (edges_.size() == 1) return {};

    auto get_start = [](const Edge& e) -> Vertex {
      if (std::holds_alternative<Segment>(e)) {
        return std::get<Segment>(e).start;
      } else {
        return std::get<Arc>(e).start();
      }
    };

    std::vector<Vertex> out;
    out.reserve(edges_.size());

    for (const auto& edge : edges_) {
      out.push_back(std::visit(get_start, edge));
    }

    return out;
  }

  VertexLocation locate_vertex(const Vertex& v) const {
    // First check if we are outside the bounding box because it is cheaper.
    // We only continue the search if we are Inside or on the Boundary.
    if (this->bounding_box().locate_vertex(v) == VertexLocation::Outside)
      return VertexLocation::Outside;

    // Helpers to check if the vertex is located on an edge (Boundary) and the
    // get the edge's winding number.
    auto check_contains_vertex = [&](const auto& e) {
      return e.contains_vertex(v);
    };
    auto get_winding_number = [&](const auto& e) {
      return e.horizontal_ray_crossings(v);
    };

    // Get contribution from each edge
    int winding_number = 0;
    for (const Edge& edge : this->edges_) {
      if (std::visit(check_contains_vertex, edge)) {
        return VertexLocation::Boundary;
      }

      winding_number += std::visit(get_winding_number, edge);
    }

    return winding_number == 0 ? VertexLocation::Outside
                               : VertexLocation::Inside;
  }

  bool intersects(const Wire& other) const {
    for (const auto& edge_a : this->edges_) {
      for (const auto& edge_b : other.edges_) {
        auto a_b_intersect = intersect_edges(edge_a, edge_b);
        if (a_b_intersect.type != EdgeIntersectionType::None) return true;
      }
    }

    return false;
  }

  bool intersects_not_tangent(const Wire& other) const {
    // Classify a point relative to a wire:
    // +1 = inside, -1 = outside, 0 = boundary.
    auto classify = [&](const Wire& wire, const Vertex& p) {
      const auto location = wire.locate_vertex(p);
      using Location = decltype(location);

      if (location == Location::Inside) return +1;
      if (location == Location::Outside) return -1;
      return 0;
    };

    // A crossing occurs only when the two samples lie strictly on
    // opposite sides of the other wire.
    auto is_crossing = [](int a, int b) { return a * b == -1; };

    struct Split {
      double t;
      bool intersection;
    };

    struct EdgeSamples {
      std::vector<Split> splits;
      std::vector<int> sides;
    };

    // Check whether the boundary of one wire crosses the other wire.
    auto has_crossing = [&](const Wire& boundary, const Wire& region) {
      std::vector<EdgeSamples> all_samples;
      all_samples.reserve(boundary.edges_.size());

      // First split every edge at all its intersections with the other wire.
      for (const auto& edge : boundary.edges_) {
        const double length =
            std::visit([](const auto& e) { return e.length(); }, edge);
        const double parameter_tolerance =
            RELATIVE_TOLERANCE / std::max(length, RELATIVE_TOLERANCE);

        EdgeSamples samples;
        samples.splits.push_back({0.0, false});
        samples.splits.push_back({1.0, false});

        for (const auto& other_edge : region.edges_) {
          const EdgeIntersection intersection = std::visit(
              [&](const auto& e1, const auto& e2) { return e1.intersect(e2); },
              edge, other_edge);

          if (intersection.type == EdgeIntersectionType::None) continue;

          // For Overlap, points contains the endpoints of the shared
          // portion, if it has finite endpoints.
          for (const auto& p : intersection.points) {
            double t = std::visit(
                [&p](const auto& e) { return e.parameter_at(p); }, edge);

            if (t < -parameter_tolerance || t > 1.0 + parameter_tolerance) {
              continue;
            }

            t = std::clamp(t, 0.0, 1.0);

            // A circle is periodic: its parameters 0 and 1 represent
            // the same point.
            if (std::holds_alternative<Circle>(edge) &&
                t >= 1.0 - parameter_tolerance) {
              t = 0.0;
            }

            if (t <= parameter_tolerance) t = 0.0;
            if (t >= 1.0 - parameter_tolerance) t = 1.0;

            samples.splits.push_back({t, true});
          }
        }

        // Sort and merge coincident split parameters.
        std::sort(samples.splits.begin(), samples.splits.end(),
                  [](const Split& a, const Split& b) { return a.t < b.t; });

        std::vector<Split> unique_splits;
        unique_splits.reserve(samples.splits.size());

        for (const auto& split : samples.splits) {
          if (!unique_splits.empty() &&
              std::abs(split.t - unique_splits.back().t) <=
                  parameter_tolerance) {
            unique_splits.back().intersection |= split.intersection;
          } else {
            unique_splits.push_back(split);
          }
        }

        samples.splits = std::move(unique_splits);

        // Sample the open interval between every pair of split points.
        for (std::size_t i = 0; i + 1 < samples.splits.size(); ++i) {
          const double t0 = samples.splits[i].t;
          const double t1 = samples.splits[i + 1].t;

          const Vertex p = std::visit(
              [t0, t1](const auto& e) { return e.point_at(0.5 * (t0 + t1)); },
              edge);
          samples.sides.push_back(classify(region, p));
        }

        all_samples.push_back(std::move(samples));
      }

      // Check transitions at intersections lying inside individual edges.
      for (const auto& samples : all_samples) {
        for (std::size_t i = 1; i + 1 < samples.splits.size(); ++i) {
          if (!samples.splits[i].intersection) continue;

          if (is_crossing(samples.sides[i - 1], samples.sides[i])) {
            return true;
          }
        }
      }

      // Check transitions at wire vertices. The samples on either side
      // of a vertex belong to different edges.
      for (std::size_t i = 0; i < all_samples.size(); ++i) {
        const std::size_t next = (i + 1) % all_samples.size();

        const auto& before = all_samples[i];
        const auto& after = all_samples[next];

        const bool intersection = before.splits.back().intersection ||
                                  after.splits.front().intersection;

        if (!intersection) continue;

        if (is_crossing(before.sides.back(), after.sides.front())) {
          return true;
        }
      }

      // A single Circle is a closed edge, so its parameterization also
      // needs to be checked across the 0/1 seam.
      if (all_samples.size() == 1 &&
          std::holds_alternative<Circle>(boundary.edges_.front())) {
        const auto& samples = all_samples.front();

        if (samples.splits.front().intersection &&
            is_crossing(samples.sides.back(), samples.sides.front())) {
          return true;
        }
      }

      return false;
    };

    // Test both boundaries. This makes the result symmetric and also
    // handles intersections at vertices of either wire.
    return has_crossing(*this, other) || has_crossing(other, *this);
  }

  std::optional<double> first_ray_intersection(const Ray& r) const {
    std::optional<double> out{std::nullopt};

    for (const auto& edge : this->edges_) {
      const auto intersections = std::visit(
          [&r](const auto& e) { return e.ray_intersection(r); }, edge);

      if (out.has_value()) {
        if (intersections[0].has_value() && *intersections[0] < *out) {
          *out = *intersections[0];
        }
      } else {
        out = intersections[0];
      }
    }

    return out;
  }

  std::vector<double> get_all_ray_intersections(const Ray& r) const {
    std::vector<double> out;

    // Get ALL intersections
    for (const auto& edge : this->edges_) {
      const auto intersections = std::visit(
          [&r](const auto& e) { return e.ray_intersection(r); }, edge);
      if (intersections[0]) out.push_back(*intersections[0]);
      if (intersections[1]) out.push_back(*intersections[1]);
    }

    // Sort intersections
    std::sort(out.begin(), out.end());

    // Remove doubles
    out.erase(std::unique(out.begin(), out.end(),
                          [&](double a, double b) {
                            return std::abs(a - b) <= ABSOLUTE_TOLERANCE;
                          }),
              out.end());

    return out;
  }

  VertexLocation locate_ray(const Ray& ray) const {
    // If we are outside the bounding box, we are surely outside the wire.
    if (this->bounding_box().locate_ray(ray) == VertexLocation::Outside)
      return VertexLocation::Outside;

    const VertexLocation origin_location = this->locate_vertex(ray.origin);

    if (origin_location != VertexLocation::Boundary) return origin_location;

    return details::locate_ray_from_intersections(
        ray, this->get_all_ray_intersections(ray),
        [this](const Vertex& p) { return this->locate_vertex(p); });
  }

  void translate(const Vertex& t) {
    for (auto& edge : edges_) {
      if (std::holds_alternative<Segment>(edge)) {
        auto& seg = std::get<Segment>(edge);
        seg.start += t;
        seg.end += t;
      } else if (std::holds_alternative<Arc>(edge)) {
        auto& arc = std::get<Arc>(edge);
        arc.center += t;
      } else {
        // Circle
        auto& circ = std::get<Circle>(edge);
        circ.center += t;
      }
    }
  }

 private:
  std::vector<Edge> edges_;

  void check_is_valid() const {
    if (edges_.empty()) {
      // Cannot have an empty edge
      const auto mssg = "Cannot have a Wire with no Edges.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (edges_.size() == 1) {
      // Make sure it is a circle
      if (std::holds_alternative<Circle>(edges_.front()) == false) {
        // Not a circle if we have a start point
        const auto mssg =
            "Cannot have a Wire with one Edge that is not a Circle.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }

      // If size == 1, no other checks to do !
      return;
    }

    // Make sure we have no circles if there are multiple edges
    for (const auto& e : edges_) {
      if (std::holds_alternative<Circle>(e)) {
        const auto mssg = "Cannot have a Wire with a Circle and other Edges.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }
    }

    // Helpers to get the start / end of an edge that IS NOT a Circle
    auto get_start = [](const Edge& e) -> Vertex {
      if (std::holds_alternative<Segment>(e)) {
        return std::get<Segment>(e).start;
      } else {
        return std::get<Arc>(e).start();
      }
    };

    auto get_end = [](const Edge& e) -> Vertex {
      if (std::holds_alternative<Segment>(e)) {
        return std::get<Segment>(e).end;
      } else {
        return std::get<Arc>(e).end();
      }
    };

    // 1) Make sure wire is enclosed: front.start = back.end
    const Vertex front_start = get_start(edges_.front());
    const Vertex back_end = get_end(edges_.back());
    if (front_start.approximately_equal(back_end) == false) {
      const auto mssg = "Cannot have a Wire that does not end where it starts.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    // 2) Make sure all edges are continuous itr.end = (itr+1).start
    for (auto it = edges_.begin(); it != --edges_.end(); it++) {
      const Vertex it_end = get_end(*it);
      const Vertex it1_start = get_start(*(it + 1));
      if (it_end.approximately_equal(it1_start) == false) {
        const auto mssg = "Cannot have a Wire that is not continuous.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }
    }
  }

  double compute_area() const {
    auto get_area = [](const auto& e) { return e.area(); };
    double area = 0.;
    for (const auto& e : edges_) area += std::visit(get_area, e);
    return area;
  }

  BoundingBox compute_bounding_box() const {
    auto get_bb = [](const auto& e) { return e.bounding_box(); };

    // Initialize bounding box with first edge
    auto bb = std::visit(get_bb, this->edges_.front());

    for (const auto& edge : edges_) {
      const auto edge_bb = std::visit(get_bb, edge);
      bb.expand(edge_bb);
    }

    return bb;
  }
};

}  // namespace scarabee::geo

#endif
