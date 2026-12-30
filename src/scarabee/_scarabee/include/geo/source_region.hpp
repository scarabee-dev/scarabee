#ifndef SCARABEE_SOURCE_REGION_H
#define SCARABEE_SOURCE_REGION_H

#include <geo/face.hpp>
#include <geo/ray.hpp>
#include <data/cross_section.hpp>
#include <utils/constants.hpp>

#include <atomic>
#include <cstdint>
#include <memory>

namespace scarabee::geo {

class SourceRegion {
 public:
  SourceRegion(const Face& f, const std::shared_ptr<CrossSection>& xs,
               std::uint32_t user_id = 0)
      : face_(f), xs_(xs), user_id_(user_id), id_(id_counter_++) {}

  // This constructor is only used for de-pickling
  SourceRegion(const Face& f, const std::shared_ptr<CrossSection>& xs,
               std::uint32_t user_id, std::uint32_t id)
      : face_(f), xs_(xs), user_id_(user_id), id_(id) {
    const std::uint32_t new_id_counter = id_ + 1;
    uint32_t current_id_counter = id_counter_.load(std::memory_order_relaxed);
    while (current_id_counter < new_id_counter &&
           !id_counter_.compare_exchange_weak(
               current_id_counter, new_id_counter, std::memory_order_release,
               std::memory_order_relaxed)) {
      // Loop body intentionally empty.
      // compare_exchange_weak updates 'current' on failure
    }
  }

  SourceRegion(const SourceRegion& other)
      : face_(other.face()),
        xs_(other.xs()),
        user_id_(other.user_id()),
        id_(id_counter_++) {}

  Face& face() { return face_; }
  const Face& face() const { return face_; }

  std::shared_ptr<CrossSection>& xs() { return xs_; }
  const std::shared_ptr<CrossSection>& xs() const { return xs_; }

  std::uint32_t& user_id() { return user_id_; }
  const std::uint32_t& user_id() const { return user_id_; }

  std::uint32_t id() const { return id_; }

  double area() const { return face_.area(); }

  bool inside(const Ray& r) const {
    return this->face_.locate_ray(r) == VertexLocation::Inside;
  }

  double distance(const Ray& r) const {
    auto first_intersection = face_.first_ray_intersection(r);

    if (first_intersection.has_value() == false) {
      return INF;
    }

    return first_intersection.value();
  }

  SourceRegion clone() const { return SourceRegion(this->face(), this->xs()); }

 private:
  Face face_;
  std::shared_ptr<CrossSection> xs_;
  std::uint32_t user_id_;
  std::uint32_t id_;

  // declared in python/geometry.cpp
  static std::atomic<std::uint32_t> id_counter_;
};

}  // namespace scarabee::geo

#endif
