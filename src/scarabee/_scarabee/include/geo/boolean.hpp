#ifndef SCARABEE_GEO_BOOLEAN_H
#define SCARABEE_GEO_BOOLEAN_H

#include <geo/face.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace scarabee::geo {

namespace boolean_details {

inline Vertex edge_start(const Edge& edge) {
  return std::visit(
      [](const auto& e) -> Vertex {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>)
          return e.start;
        else if constexpr (std::is_same_v<T, Arc>)
          return e.start();
        else
          return e.point_at(0.0);
      },
      edge);
}

inline Vertex edge_end(const Edge& edge) {
  return std::visit(
      [](const auto& e) -> Vertex {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>)
          return e.end;
        else if constexpr (std::is_same_v<T, Arc>)
          return e.end();
        else
          return e.point_at(1.0);
      },
      edge);
}

inline Vertex edge_midpoint(const Edge& edge) {
  return std::visit([](const auto& e) { return e.point_at(0.5); }, edge);
}

inline double edge_length(const Edge& edge) {
  return std::visit([](const auto& e) { return e.length(); }, edge);
}

inline double edge_parameter_at(const Edge& edge, const Vertex& p) {
  return std::visit(
      [&](const auto& e) -> double {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Arc>) {
          return e.parameter_at(p);
        } else {
          return e.parameter_at(p);
        }
      },
      edge);
}

inline Vertex edge_tangent_at_start(const Edge& edge) {
  return std::visit(
      [&](const auto& e) -> Vertex {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>)
          return e.end - e.start;
        else if constexpr (std::is_same_v<T, Arc>)
          return e.tangent(e.start());
        else
          return e.tangent(e.point_at(0.0));
      },
      edge);
}

inline Vertex edge_tangent_at_end(const Edge& edge) {
  return std::visit(
      [&](const auto& e) -> Vertex {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>)
          return e.end - e.start;
        else if constexpr (std::is_same_v<T, Arc>)
          return e.tangent(e.end());
        else
          return e.tangent(e.point_at(1.0));
      },
      edge);
}

inline Vertex edge_tangent_at_midpoint(const Edge& edge) {
  return std::visit(
      [&](const auto& e) -> Vertex {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>)
          return e.end - e.start;
        else if constexpr (std::is_same_v<T, Arc>)
          return e.tangent(e.point_at(0.5));
        else
          return e.tangent(e.point_at(0.5));
      },
      edge);
}

inline Edge subedge(const Edge& edge, double t0, double t1) {
  return std::visit(
      [&](const auto& e) -> Edge {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>) {
          return Segment(e.point_at(t0), e.point_at(t1));
        } else if constexpr (std::is_same_v<T, Arc>) {
          const double sweep = e.sweep();
          return Arc(e.center, e.radius, e.phi_start + t0 * sweep,
                     e.phi_start + t1 * sweep);
        } else {
          return Arc(e.center, e.radius, TWO_PI * t0, TWO_PI * t1);
        }
      },
      edge);
}

inline Edge reverse_edge(const Edge& edge) {
  return std::visit(
      [](const auto& e) -> Edge {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, Segment>) {
          return Segment(e.end, e.start);
        } else if constexpr (std::is_same_v<T, Arc>) {
          return Arc(e.center, e.radius, e.phi_end, e.phi_start);
        } else {
          // A Circle has no traversal direction. Inner circles are handled by
          // boundary_edges() and expanded into clockwise semicircular Arcs.
          return e;
        }
      },
      edge);
}

inline bool same_edge_piece(const Edge& a, const Edge& b) {
  const Vertex a0 = edge_start(a), a1 = edge_end(a);
  const Vertex b0 = edge_start(b), b1 = edge_end(b);
  if (!((a0 == b0 && a1 == b1) || (a0 == b1 && a1 == b0))) return false;
  return (edge_midpoint(a) - edge_midpoint(b)).norm() <=
         10.0 * ABSOLUTE_TOLERANCE;
}

inline void add_unique_edge(std::vector<Edge>& edges, const Edge& edge) {
  for (const auto& existing : edges) {
    if (same_edge_piece(existing, edge)) return;
  }
  edges.push_back(edge);
}

inline std::vector<Edge> split_edge(const Edge& edge,
                                    const std::vector<double>& parameters) {
  if (std::holds_alternative<Circle>(edge) && parameters.size() == 2 &&
      parameters.front() == 0.0 && parameters.back() == 1.0) {
    return {edge};
  }

  std::vector<Edge> pieces;
  pieces.reserve(parameters.size() > 0 ? parameters.size() - 1 : 0);
  for (std::size_t i = 0; i + 1 < parameters.size(); ++i) {
    const double t0 = parameters[i];
    const double t1 = parameters[i + 1];
    if (t1 - t0 <= ABSOLUTE_TOLERANCE) continue;
    pieces.push_back(subedge(edge, t0, t1));
  }
  return pieces;
}

// Return the face boundary with the represented material on its left:
// outer wire CCW and inner wire CW. Face stores its inner wire CCW, so it
// must be reversed for the Boolean boundary walk.
inline std::vector<Edge> boundary_edges(const Face& face) {
  std::vector<Edge> out = face.outer_wire().edges();
  if (!face.inner_wire()) return out;

  const auto& inner = *face.inner_wire();
  if (inner.edges().size() == 1 &&
      std::holds_alternative<Circle>(inner.edges().front())) {
    // Circle has a fixed CCW parameterization and cannot itself be reversed.
    // Two CW semicircles give it explicit endpoints for stitching.
    const Circle& c = std::get<Circle>(inner.edges().front());
    out.emplace_back(Arc(c.center, c.radius, 0.0, -PI));
    out.emplace_back(Arc(c.center, c.radius, -PI, -TWO_PI));
    return out;
  }

  const auto& edges = inner.edges();
  for (auto it = edges.rbegin(); it != edges.rend(); ++it) {
    out.push_back(reverse_edge(*it));
  }
  return out;
}

inline void collect_intersections(const Edge& edge,
                                  const std::vector<Edge>& other_edges,
                                  std::vector<double>& parameters) {
  const double length = edge_length(edge);
  const double ptol = ABSOLUTE_TOLERANCE / std::max(length, ABSOLUTE_TOLERANCE);

  for (const auto& other : other_edges) {
    const EdgeIntersection intersection = intersect_edges(edge, other);
    for (const auto& p : intersection.points) {
      double t = edge_parameter_at(edge, p);
      if (t < -ptol || t > 1.0 + ptol) continue;
      t = std::clamp(t, 0.0, 1.0);
      if (std::holds_alternative<Circle>(edge) && t >= 1.0 - ptol) t = 0.0;
      if (t <= ptol) t = 0.0;
      if (t >= 1.0 - ptol) t = 1.0;
      parameters.push_back(t);
    }
  }
}

inline std::vector<Edge> candidate_boundary(const Face& source,
                                            const Face& clip,
                                            bool source_is_first,
                                            bool keep_outside) {
  const auto source_edges = boundary_edges(source);
  const auto clip_edges = boundary_edges(clip);
  std::vector<Edge> retained;

  for (const auto& edge : source_edges) {
    std::vector<double> parameters{0.0, 1.0};
    collect_intersections(edge, clip_edges, parameters);
    std::sort(parameters.begin(), parameters.end());

    const double length = edge_length(edge);
    const double ptol =
        ABSOLUTE_TOLERANCE / std::max(length, ABSOLUTE_TOLERANCE);
    parameters.erase(std::unique(parameters.begin(), parameters.end(),
                                 [ptol](double a, double b) {
                                   return std::abs(a - b) <= ptol;
                                 }),
                     parameters.end());

    if (parameters.empty() || parameters.front() != 0.0)
      parameters.insert(parameters.begin(), 0.0);
    if (parameters.back() != 1.0) parameters.push_back(1.0);

    for (const auto& piece : split_edge(edge, parameters)) {
      const Vertex midpoint = edge_midpoint(piece);
      const VertexLocation location = clip.locate_vertex(midpoint);
      if ((!keep_outside && location == VertexLocation::Inside) ||
          (keep_outside && location == VertexLocation::Outside)) {
        add_unique_edge(retained, piece);
      } else if (location == VertexLocation::Boundary && source_is_first) {
        // For coincident portions, retain only the first operand's copy.
        // The direction check is important for union: oppositely directed
        // coincident boundaries have material on opposite sides and form an
        // internal seam, not part of the union boundary.
        bool same_direction = false;
        const Vertex midpoint = edge_midpoint(piece);
        const Vertex source_tangent = edge_tangent_at_midpoint(piece);
        for (const auto& clip_edge : clip_edges) {
          const double clip_length = edge_length(clip_edge);
          const double clip_ptol =
              ABSOLUTE_TOLERANCE / std::max(clip_length, ABSOLUTE_TOLERANCE);
          const double t = edge_parameter_at(clip_edge, midpoint);
          if (t < -clip_ptol || t > 1.0 + clip_ptol) continue;
          if ((std::visit(
                   [&](const auto& e) {
                     return e.point_at(std::clamp(t, 0.0, 1.0));
                   },
                   clip_edge) -
               midpoint)
                  .norm() > 10.0 * ABSOLUTE_TOLERANCE)
            continue;

          const Vertex clip_tangent = std::visit(
              [&](const auto& e) {
                using T = std::decay_t<decltype(e)>;
                if constexpr (std::is_same_v<T, Segment>)
                  return e.end - e.start;
                else if constexpr (std::is_same_v<T, Arc>)
                  return e.tangent(midpoint);
                else
                  return e.tangent(midpoint);
              },
              clip_edge);
          same_direction = source_tangent.dot(clip_tangent) > 0.0;
          break;
        }
        if (same_direction) add_unique_edge(retained, piece);
      }
    }
  }
  return retained;
}

inline double positive_turn(const Vertex& incoming, const Vertex& outgoing) {
  double angle = std::atan2(incoming.cross(outgoing), incoming.dot(outgoing));
  if (angle < 0.0) angle += TWO_PI;
  return angle;
}

inline std::vector<Wire> stitch_wires(std::vector<Edge> edges) {
  std::vector<Wire> wires;
  std::vector<bool> used(edges.size(), false);

  // A complete Circle is already a closed wire. Its canonical orientation is
  // CCW; clockwise full circles were expanded into two Arc fragments above.
  for (std::size_t i = 0; i < edges.size(); ++i) {
    if (!used[i] && std::holds_alternative<Circle>(edges[i])) {
      wires.emplace_back(std::vector<Edge>{edges[i]});
      used[i] = true;
    }
  }

  for (std::size_t seed = 0; seed < edges.size(); ++seed) {
    if (used[seed]) continue;

    std::vector<Edge> loop;
    loop.push_back(edges[seed]);
    used[seed] = true;
    const Vertex first = edge_start(edges[seed]);
    Vertex current = edge_end(edges[seed]);
    Vertex incoming = edge_tangent_at_end(edges[seed]);

    for (std::size_t count = 0; count <= edges.size(); ++count) {
      if (current == first) break;

      std::optional<std::size_t> next;
      double best_turn = std::numeric_limits<double>::infinity();
      for (std::size_t j = 0; j < edges.size(); ++j) {
        if (used[j] || !(edge_start(edges[j]) == current)) continue;
        const Vertex tangent = edge_tangent_at_start(edges[j]);
        // Follow the boundary that keeps the intersected region on the left.
        const double turn = positive_turn(incoming * -1.0, tangent);
        const double clockwise_turn = (turn == 0.0 ? TWO_PI : TWO_PI - turn);
        if (clockwise_turn < best_turn) {
          best_turn = clockwise_turn;
          next = j;
        }
      }

      if (!next) break;
      loop.push_back(edges[*next]);
      used[*next] = true;
      incoming = edge_tangent_at_end(edges[*next]);
      current = edge_end(edges[*next]);
    }

    if (current == first) {
      wires.emplace_back(loop);
    } else {
      const auto mssg =
          "Boolean operation could not stitch all boundary fragments into "
          "closed wires. The input may contain a degenerate or "
          "tolerance-sensitive intersection.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }
  return wires;
}

// A point just inside the geometrically enclosed area of a loop. The sign of
// the loop's signed area determines whether its interior is to the left or
// right of its directed boundary.
inline Vertex interior_sample(const Wire& wire) {
  const Edge& edge = wire.edges().front();
  const Vertex p = edge_midpoint(edge);
  Vertex tangent = edge_tangent_at_midpoint(edge);
  const double n = tangent.norm();
  if (n == 0.0) return p;
  tangent /= n;
  const double scale = std::max(1.0, edge_length(edge));
  const double eps = std::max(100.0 * ABSOLUTE_TOLERANCE, 1.0e-7 * scale);
  const double side = wire.area() >= 0.0 ? 1.0 : -1.0;
  return p + side * eps * Vertex(-tangent.y, tangent.x);
}

inline Wire reverse_wire(const Wire& wire) {
  std::vector<Edge> reversed;
  reversed.reserve(wire.edges().size());
  for (auto it = wire.edges().rbegin(); it != wire.edges().rend(); ++it) {
    if (std::holds_alternative<Circle>(*it)) {
      // A one-edge Circle is orientation-independent geometrically. It is
      // never necessary to reverse it for the supported output topology.
      reversed.push_back(*it);
    } else {
      reversed.push_back(reverse_edge(*it));
    }
  }
  return Wire(reversed);
}

}  // namespace boolean_details

/*
 * Compute the planar union or intersection of two Faces. The result is a
 * vector because either operation may produce disconnected components.
 * Face currently supports one inner wire per connected component. Arc
 * fragments retain their signed sweep throughout splitting and stitching.
 * The input Face convention is that outer and inner wires are both stored
 * CCW; this routine reverses inner boundaries for the boundary walk and
 * converts output hole loops back to Face's CCW inner-wire convention.
 */
inline std::vector<Face> boolean_combine(const Face& a, const Face& b,
                                         bool keep_outside) {
  using namespace boolean_details;

  const auto& aa = a.bounding_box();
  const auto& bb = b.bounding_box();
  if (aa.high.x < bb.low.x - ABSOLUTE_TOLERANCE ||
      bb.high.x < aa.low.x - ABSOLUTE_TOLERANCE ||
      aa.high.y < bb.low.y - ABSOLUTE_TOLERANCE ||
      bb.high.y < aa.low.y - ABSOLUTE_TOLERANCE) {
    // Disjoint intersection is empty, whereas disjoint union preserves both
    // connected components.
    if (keep_outside) return {a, b};
    return {};
  }

  auto edges = candidate_boundary(a, b, true, keep_outside);
  auto edges_b = candidate_boundary(b, a, false, keep_outside);
  for (const auto& edge : edges_b) add_unique_edge(edges, edge);
  if (edges.empty()) return {};

  auto loops = stitch_wires(std::move(edges));
  if (loops.empty()) return {};

  // Build the smallest-containing-loop parent relation. Use absolute area:
  // clockwise hole boundaries have negative signed area.
  std::vector<std::optional<std::size_t>> parent(loops.size());
  std::vector<double> abs_area(loops.size());
  std::vector<Vertex> samples;
  samples.reserve(loops.size());
  for (std::size_t i = 0; i < loops.size(); ++i) {
    abs_area[i] = std::abs(loops[i].area());
    samples.push_back(interior_sample(loops[i]));
  }

  for (std::size_t i = 0; i < loops.size(); ++i) {
    double smallest_parent_area = std::numeric_limits<double>::infinity();
    for (std::size_t j = 0; j < loops.size(); ++j) {
      if (i == j || abs_area[j] <= abs_area[i]) continue;
      if (loops[j].locate_vertex(samples[i]) == VertexLocation::Inside &&
          abs_area[j] < smallest_parent_area) {
        smallest_parent_area = abs_area[j];
        parent[i] = j;
      }
    }
  }

  auto nesting_depth = [&](std::size_t i) {
    std::size_t depth = 0;
    std::optional<std::size_t> p = parent[i];
    std::size_t guard = 0;
    while (p && guard++ < loops.size()) {
      ++depth;
      p = parent[*p];
    }
    return depth;
  };

  std::vector<Face> result;
  for (std::size_t i = 0; i < loops.size(); ++i) {
    // Even nesting levels bound material components; odd levels are holes.
    if (nesting_depth(i) % 2 != 0) continue;

    Wire outer = loops[i];
    if (outer.area() < 0.0) outer = reverse_wire(outer);

    std::optional<Wire> hole;
    for (std::size_t j = 0; j < loops.size(); ++j) {
      if (!parent[j] || *parent[j] != i || nesting_depth(j) % 2 == 0) continue;
      if (hole) {
        const auto mssg =
            "Boolean operation produced a component with multiple holes, "
            "which the current Face type cannot represent.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }

      Wire inner = loops[j];
      // Face computes area = outer.area - inner.area and therefore expects
      // its inner wire to have positive (CCW) signed area.
      if (inner.area() < 0.0) inner = reverse_wire(inner);
      hole = std::move(inner);
    }

    result.emplace_back(outer, hole);
  }

  return result;
}

inline std::vector<Face> face_intersection(const Face& a, const Face& b) {
  return boolean_combine(a, b, false);
}

inline std::vector<Face> face_union(const Face& a, const Face& b) {
  return boolean_combine(a, b, true);
}

}  // namespace scarabee::geo

#endif
