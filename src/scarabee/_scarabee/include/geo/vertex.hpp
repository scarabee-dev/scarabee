#ifndef SCARABEE_GEO_VERTEX_H
#define SCARABEE_GEO_VERTEX_H

#include <geo/constants.hpp>

#include <cereal/cereal.hpp>

#include <algorithm>
#include <cmath>
#include <ostream>

namespace scarabee::geo {

namespace details {

inline bool same_doubles(double a, double b) {
  const double diff = std::abs(a - b);
  const double mx = std::max(std::abs(a), std::abs(b));
  return diff <= std::max(ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE * mx);
}

}  // namespace details

struct Vertex {
  double x, y;

  Vertex(double ix, double iy) : x(ix), y(iy) {}

  double norm() const { return std::hypot(x, y); }

  double dot(const Vertex& v) const { return this->x * v.x + this->y * v.y; }

  double cross(const Vertex& v) const { return this->x * v.y - this->y * v.x; }

  bool approximately_equal(const Vertex& v) const {
    return details::same_doubles(this->x, v.x) &&
           details::same_doubles(this->y, v.y);
  }

  bool operator==(const Vertex& v) const {
    return this->approximately_equal(v);
    // return this->x == v.x && this->y == v.y;
  }

  bool operator!=(const Vertex& v) const { return !((*this) == v); }

  Vertex operator-() const { return Vertex(-this->x, -this->y); }

  Vertex& operator+=(const Vertex& v) {
    this->x += v.x;
    this->y += v.y;
    return *this;
  }

  Vertex& operator-=(const Vertex& v) {
    this->x -= v.x;
    this->y -= v.y;
    return *this;
  }

  Vertex& operator*=(double c) {
    this->x *= c;
    this->y *= c;
    return *this;
  }

  Vertex& operator/=(double c) { return this->operator*=(1. / c); }

  Vertex operator+(const Vertex& v) const {
    Vertex out(*this);
    out += v;
    return out;
  }

  Vertex operator-(const Vertex& v) const {
    Vertex out(*this);
    out -= v;
    return out;
  }

  Vertex operator*(double c) const {
    Vertex out(*this);
    out *= c;
    return out;
  }

  Vertex operator/(double c) const {
    Vertex out(*this);
    out /= c;
    return out;
  }

 private:
  Vertex() : x(0.), y(0.) {}

  friend class cereal::access;
  template <class Archive>
  void serialize(Archive& arc) {
    arc(CEREAL_NVP(x), CEREAL_NVP(y));
  }
};

inline Vertex operator*(double c, const Vertex& v) { return v * c; }

inline std::ostream& operator<<(std::ostream& s, const Vertex& v) {
  s << '(' << v.x << ", " << v.y << ")";
  return s;
}

}  // namespace scarabee::geo

#endif
