#ifndef SCARABEE_GEO_BOUNDING_BOX_H
#define SCARABEE_GEO_BOUNDING_BOX_H

#include <geo/constants.hpp>
#include <geo/ray.hpp>
#include <geo/vertex.hpp>
#include <geo/vertex_location.hpp>

#include <utils/logging.hpp>
#include <utils/scarabee_exception.hpp>

#include <cereal/cereal.hpp>

namespace scarabee::geo {

struct BoundingBox {
  Vertex low, high;

  BoundingBox(const Vertex& l, const Vertex& h) : low(l), high(h) {
    if (low.x > high.x || low.y > high.y) {
      const auto mssg =
          "Lower-left of BoundingBox is not less than upper-right.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }

  VertexLocation locate_vertex(const Vertex& v) const {
    const double abs_dx_low = std::abs(v.x - low.x);
    const double abs_dx_high = std::abs(v.x - high.x);
    const double abs_dy_low = std::abs(v.y - low.y);
    const double abs_dy_high = std::abs(v.y - high.y);

    // First, check if we are on a corner
    if ((abs_dx_low < ABSOLUTE_TOLERANCE && abs_dy_low < ABSOLUTE_TOLERANCE) ||
        (abs_dx_low < ABSOLUTE_TOLERANCE && abs_dy_high < ABSOLUTE_TOLERANCE) ||
        (abs_dx_high < ABSOLUTE_TOLERANCE && abs_dy_low < ABSOLUTE_TOLERANCE) ||
        (abs_dx_high < ABSOLUTE_TOLERANCE &&
         abs_dy_high < ABSOLUTE_TOLERANCE)) {
      return VertexLocation::Boundary;
    }

    // First check if we are on an x boundary
    if ((v.y >= low.y && v.y <= high.y) &&
        (abs_dx_low < ABSOLUTE_TOLERANCE || abs_dx_high < ABSOLUTE_TOLERANCE))
      return VertexLocation::Boundary;

    // Next, check if we are on a y boundary
    if ((v.x >= low.x && v.x <= high.x) &&
        (abs_dy_low < ABSOLUTE_TOLERANCE || abs_dy_high < ABSOLUTE_TOLERANCE))
      return VertexLocation::Boundary;

    // Check if outside
    if (v.x < low.x || v.x > high.x || v.y < low.y || v.y > high.y)
      return VertexLocation::Outside;

    // Must be inside
    return VertexLocation::Inside;
  }

  VertexLocation locate_ray(const Ray& r) const {
    const auto origin_loc = this->locate_vertex(r.origin);

    if (origin_loc != VertexLocation::Boundary) return origin_loc;

    const double abs_dx_low = std::abs(r.origin.x - low.x);
    const double abs_dx_high = std::abs(r.origin.x - high.x);
    const double abs_dy_low = std::abs(r.origin.y - low.y);
    const double abs_dy_high = std::abs(r.origin.y - high.y);

    // Only need to disambiguate if we are on the surface !
    // First, check 4 corners
    if (abs_dx_high < ABSOLUTE_TOLERANCE && abs_dy_high < ABSOLUTE_TOLERANCE) {
      // Corner I
      return r.direction.x() < 0. && r.direction.y() < 0.
                 ? VertexLocation::Inside
                 : VertexLocation::Outside;
    } else if (abs_dx_low < ABSOLUTE_TOLERANCE &&
               abs_dy_high < ABSOLUTE_TOLERANCE) {
      // Corner II
      return r.direction.x() > 0. && r.direction.y() < 0.
                 ? VertexLocation::Inside
                 : VertexLocation::Outside;
    } else if (abs_dx_low < ABSOLUTE_TOLERANCE &&
               abs_dy_low < ABSOLUTE_TOLERANCE) {
      // Corner III
      return r.direction.x() > 0. && r.direction.y() > 0.
                 ? VertexLocation::Inside
                 : VertexLocation::Outside;
    } else if (abs_dx_high < ABSOLUTE_TOLERANCE &&
               abs_dy_low < ABSOLUTE_TOLERANCE) {
      // Corner IV
      return r.direction.x() < 0. && r.direction.y() > 0.
                 ? VertexLocation::Inside
                 : VertexLocation::Outside;
    } else if (abs_dx_high < ABSOLUTE_TOLERANCE) {
      // +x surface
      return r.direction.x() < 0. ? VertexLocation::Inside
                                  : VertexLocation::Outside;
    } else if (abs_dx_low < ABSOLUTE_TOLERANCE) {
      // -x surface
      return r.direction.x() > 0. ? VertexLocation::Inside
                                  : VertexLocation::Outside;
    } else if (abs_dy_high < ABSOLUTE_TOLERANCE) {
      // +y surface
      return r.direction.y() < 0. ? VertexLocation::Inside
                                  : VertexLocation::Outside;
    } else {
      // -y surface
      return r.direction.y() > 0. ? VertexLocation::Inside
                                  : VertexLocation::Outside;
    }
  }

  void expand(const BoundingBox& new_bb) {
    if (new_bb.low.x < low.x) low.x = new_bb.low.x;
    if (new_bb.low.y < low.y) low.y = new_bb.low.y;
    if (new_bb.high.x > high.x) high.x = new_bb.high.x;
    if (new_bb.high.y > high.y) high.y = new_bb.high.y;
  }

 private:
  BoundingBox() : low(-1., -1.), high(1., 1.) {}

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& arc) {
    arc(CEREAL_NVP(low), CEREAL_NVP(high));
  }
};

}  // namespace scarabee::geo

#endif
