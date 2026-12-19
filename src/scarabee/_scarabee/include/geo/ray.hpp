#ifndef SCARABEE_GEO_RAY_H
#define SCARABEE_GEO_RAY_H

#include <geo/vertex.hpp>
#include <geo/direction.hpp>

namespace scarabee::geo {

struct Ray {
  Vertex origin;
  Direction direction;

  Vertex point_at(double t) const { return origin + t * direction; }
};

}  // namespace scarabee::geo

#endif
