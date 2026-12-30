#ifndef SCARABEE_GEO_DIRECTION_H
#define SCARABEE_GEO_DIRECTION_H

#include <geo/vertex.hpp>
#include <utils/logging.hpp>
#include <utils/scarabee_exception.hpp>

#include <cereal/cereal.hpp>
#include <cereal/types/base_class.hpp>

namespace scarabee::geo {

struct Direction : protected Vertex {
  Direction(double ix, double iy) : Vertex(ix, iy) {
    const double inorm = Vertex::norm();
    if (inorm == 0.) {
      const auto mssg = "Cannot create Direction from a zero magnitude.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    // Normalize vector by initial norm
    Vertex::operator/=(inorm);
  }

  double x() const { return Vertex::x; }
  double y() const { return Vertex::y; }

  double norm() const { return Vertex::norm(); }

  double dot(const Vertex& v) const { return Vertex::dot(v); }
  double dot(const Direction& d) const { return Vertex::dot(d); }

  double cross(const Vertex& v) const { return Vertex::cross(v); }
  double cross(const Direction& d) const { return Vertex::cross(d); }

  bool operator==(const Direction& other) const {
    return Vertex::operator==(other);
  }

  bool operator!=(const Direction& other) const {
    return Vertex::operator!=(other);
  }

  Direction operator-() const { return Direction(-this->x(), -this->y()); }

  Vertex operator*(double c) const { return Vertex::operator*(c); }

  Vertex operator/(double c) const { return Vertex::operator/(c); }

  Vertex operator+(const Vertex& v) const { return Vertex::operator+(v); }
  Vertex operator+(const Direction& d) const { return Vertex::operator+(d); }

  Vertex operator-(const Vertex& v) const { return Vertex::operator-(v); }
  Vertex operator-(const Direction& d) const { return Vertex::operator-(d); }

 private:
  Direction() : Vertex(1., 0.) {}

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& arc) {
    arc(cereal::base_class<Vertex>(this));
  }
};

inline Vertex operator*(double c, const Direction& d) { return d * c; }

inline std::ostream& operator<<(std::ostream& s, const Direction& v) {
  s << '<' << v.x() << ", " << v.y() << ">";
  return s;
}

}  // namespace scarabee::geo

#endif
