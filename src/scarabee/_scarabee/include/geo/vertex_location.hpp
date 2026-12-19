#ifndef SCARABEE_GEO_VERTEX_LOCATION_H
#define SCARABEE_GEO_VERTEX_LOCATION_H

#include <ostream>

namespace scarabee::geo {

enum class VertexLocation { Outside, Inside, Boundary };

inline std::ostream& operator<<(std::ostream& s, VertexLocation pl) {
  switch (pl) {
    case VertexLocation::Outside:
      s << "VertexLocation::Outside";
      break;
    case VertexLocation::Inside:
      s << "VertexLocation::Inside";
      break;
    case VertexLocation::Boundary:
      s << "VertexLocation::Boundary";
      break;
  }

  return s;
}

}  // namespace scarabee::geo

#endif
