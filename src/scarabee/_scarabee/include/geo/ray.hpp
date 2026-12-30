#ifndef SCARABEE_GEO_RAY_H
#define SCARABEE_GEO_RAY_H

#include <geo/vertex.hpp>
#include <geo/direction.hpp>

#include <cereal/cereal.hpp>

namespace scarabee::geo {

struct Ray {
  Vertex origin;
  Direction direction;

  Vertex point_at(double t) const { return origin + t * direction; }

 private:
  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& arc) {
    arc(CEREAL_NVP(origin), CEREAL_NVP(direction));
  }
};

}  // namespace scarabee::geo

#endif
