#ifndef SCARABEE_GEOMETRY_H
#define SCARABEE_GEOMETRY_H

#include <geo/source_region.hpp>
#include <utils/logging.hpp>
#include <utils/scarabee_exception.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

namespace scarabee::geo {

class Geometry {
 public:
  enum class Type { Rectangular, RightTriangular, Hexagonal };

 public:
  Geometry(std::vector<std::shared_ptr<SourceRegion>> source_regions, Type type,
           const std::vector<double>& x_bounds,
           const std::vector<double>& y_bounds)
      : source_regions_(std::move(source_regions)),
        x_(x_bounds),
        y_(y_bounds),
        regions_(),
        bounding_box_(Vertex(0., 0.), Vertex(1., 1.)),
        area_(0.),
        type_(type) {
    if (x_.size() < 2) {
      auto mssg = "Must provide at least two x boundaries.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (y_.size() < 2) {
      auto mssg = "Must provide at least two y boundaries.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (std::is_sorted(x_.begin(), x_.end()) == false) {
      auto mssg = "x grid is not sorted";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (std::is_sorted(y_.begin(), y_.end()) == false) {
      auto mssg = "y grid is not sorted";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    // Make sure two x boundaries are not nearly identical
    for (std::size_t i = 0; i < x_.size() - 1; i++) {
      if (x_[i + 1] - x_[i] < ABSOLUTE_TOLERANCE) {
        auto mssg =
            "Two of provided x boundaries are identical to within geometry "
            "tolerance.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }
    }

    // Make sure two y boundaries are not nearly identical
    for (std::size_t i = 0; i < x_.size() - 1; i++) {
      if (x_[i + 1] - x_[i] < ABSOLUTE_TOLERANCE) {
        auto mssg =
            "Two of provided x boundaries are identical to within geometry "
            "tolerance.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }
    }

    if (source_regions_.empty()) {
      auto mssg = "No source regions provided.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    // Get bounding box of first face
    bounding_box_ = source_regions_.front()->face().bounding_box();

    // Accumulate area, grow the bounding box, and fill regions
    regions_.resize(nx() * ny(), {});
    area_ = 0.;
    std::set<std::size_t> sr_bins;
    for (std::size_t i = 0; i < source_regions_.size(); i++) {
      const SourceRegion& sr = *source_regions_[i];
      const auto sr_bb = sr.face().bounding_box();
      bounding_box_.expand(sr_bb);
      area_ += sr.area();

      sr_bins.clear();

      // Check all vertices along the outer wire
      const auto vertices = sr.face().outer_wire().get_all_vertices();
      const Vertex sr_bb_center(0.5 * (sr_bb.low.x + sr_bb.high.x),
                                0.5 * (sr_bb.low.y + sr_bb.high.y));
      for (const auto& V : vertices) {
        auto dir = sr_bb_center - V;
        auto maybe_bin = this->locate_bin(Ray(V, Direction(dir.x, dir.y)));
        if (maybe_bin) sr_bins.insert(*maybe_bin);
      }

      // Also check the bounding box center
      auto maybe_bin = this->locate_bin(Ray(sr_bb_center, Direction(1., 0.)));
      if (maybe_bin) sr_bins.insert(*maybe_bin);

      // If we don't have any bins, there is a big problem
      if (sr_bins.empty()) {
        auto mssg = "The source region at index " + std::to_string(i) +
                    " is outside the search grid.";
        spdlog::error(mssg);
        throw ScarabeeException(mssg);
      }

      // Save all bins
      for (const auto bin : sr_bins) regions_[bin].push_back(i);
    }

    // Make sure the bounding box agrees with the grids
    if (std::abs(bounding_box_.low.x - x_.front()) > ABSOLUTE_TOLERANCE) {
      auto mssg =
          "The x grid boundaries do not agree with the bounding box of the "
          "source regions.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (std::abs(bounding_box_.high.x - x_.back()) > ABSOLUTE_TOLERANCE) {
      auto mssg =
          "The x grid boundaries do not agree with the bounding box of the "
          "source regions.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (std::abs(bounding_box_.low.y - y_.front()) > ABSOLUTE_TOLERANCE) {
      auto mssg =
          "The y grid boundaries do not agree with the bounding box of the "
          "source regions.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    if (std::abs(bounding_box_.high.y - y_.back()) > ABSOLUTE_TOLERANCE) {
      auto mssg =
          "The y grid boundaries do not agree with the bounding box of the "
          "source regions.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }
  }

  std::size_t size() const { return source_regions_.size(); }

  Type type() const { return type_; }

  std::size_t nx() const { return x_.size() - 1; }
  std::size_t ny() const { return y_.size() - 1; }

  const std::vector<double>& x_bounds() const { return x_; }
  const std::vector<double>& y_bounds() const { return y_; }

  const std::vector<std::shared_ptr<SourceRegion>>& source_regions() const {
    return source_regions_;
  }

  double area() const { return area_; }

  const BoundingBox& bounding_box() const { return bounding_box_; }

  std::shared_ptr<const SourceRegion> operator[](std::size_t i) const {
    return source_regions_[i];
  }

  const std::shared_ptr<SourceRegion>& operator[](std::size_t i) {
    return source_regions_[i];
  }

  std::optional<std::size_t> locate_bin(const Ray& r) const {
    auto locate = [](const std::vector<double>& boundaries, double coord,
                     double direction) -> std::optional<std::size_t> {
      const std::size_t nbins = boundaries.size() - 1;

      if (coord + ABSOLUTE_TOLERANCE < boundaries.front())
        // Below the first grid value
        return std::nullopt;
      else if (coord - ABSOLUTE_TOLERANCE > boundaries.back())
        // Above the last grid value
        return std::nullopt;

      for (std::size_t i = 0; i <= nbins; i++) {
        const double low = boundaries[i];
        const double high = boundaries[i + 1];
        const double abs_dlow = std::abs(coord - low);
        const double abs_dhigh = std::abs(coord - high);

        if (i == 0 && abs_dlow < ABSOLUTE_TOLERANCE && direction < 0.)
          return std::nullopt;
        else if (i == nbins && abs_dhigh < ABSOLUTE_TOLERANCE && direction > 0.)
          return std::nullopt;
        else if (((low < coord - ABSOLUTE_TOLERANCE) ||
                  (abs_dlow < ABSOLUTE_TOLERANCE && direction > 0.)) &&
                 ((coord + ABSOLUTE_TOLERANCE < high) ||
                  (abs_dhigh < ABSOLUTE_TOLERANCE && direction < 0.)))
          return i;
      }
      return std::nullopt;
    };

    auto i = locate(x_, r.origin.x, r.direction.x());
    auto j = locate(y_, r.origin.y, r.direction.y());

    if (!i || !j) return std::nullopt;

    return nx() * j.value() + i.value();
  }

  std::optional<std::size_t> locate_ray(const Ray& r) const {
    auto bin = locate_bin(r);

    if (!bin) return std::nullopt;

    const auto& sr_inds = regions_[bin.value()];
    for (const auto ind : sr_inds) {
      if (source_regions_[ind]->face().locate_ray(r) ==
          VertexLocation::Inside) {
        return ind;
      }
    }

    return std::nullopt;
  }

  std::vector<std::pair<double, std::optional<std::size_t>>> trace_ray(
      const Ray& r_orig) const {
    // List of distance, SourceRegion index pairs
    std::vector<std::pair<double, std::optional<std::size_t>>> out;

    // Current ray
    auto r_current = r_orig;

    // Get the starting source region index
    auto maybe_sr_ind = this->locate_ray(r_current);

    // Starts outside the geometry. See if it will enter.
    if (maybe_sr_ind.has_value() == false) {
      double dist_to_geom_entry = this->distance_to_next_sr(r_current);
      // Store a single pair with no index and reutrn.
      out.emplace_back(dist_to_geom_entry, std::nullopt);
      if (dist_to_geom_entry == INF) {
        // We never enter the geometry, so just return now.
        return out;
      }

      // Move the ray to the entry point
      r_current.origin += dist_to_geom_entry * r_current.direction;

      // Get the current source region
      maybe_sr_ind = this->locate_ray(r_current);
    }

    if (maybe_sr_ind.has_value() == false) {
      // If we aren't in a soure region here, this is a problem.
      const auto mssg = "The Ray is not located inside any SourceRegion.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    while (maybe_sr_ind.has_value()) {
      double dist_sr = source_regions_[*maybe_sr_ind]->distance(r_current);
      out.emplace_back(dist_sr, maybe_sr_ind);
      r_current.origin += dist_sr * r_current.direction;
      maybe_sr_ind = this->locate_ray(r_current);
    }

    // Once here, we are no longer inside a source region. Make sure it isn't
    // possible to re-enter. That would mean the geometry has holes !
    double dist_to_geom_reentry = this->distance_to_next_sr(r_current);
    if (dist_to_geom_reentry != INF) {
      std::stringstream mssg;
      mssg << "Encountered a hole in the geometry at " << r_current.origin
           << " pointing in direction " << r_current.direction << ".";
      const auto mssg_str = mssg.str();
      spdlog::error(mssg_str);
      throw ScarabeeException(mssg_str);
    }

    return out;
  }

  double distance_to_next_sr(const Ray& r) const {
    Ray r_loc = r;

    auto maybe_bin = locate_bin(r_loc);
    auto maybe_sr_ind = this->locate_ray(r_loc);

    // If we start in a source region, we check this case immediately
    if (maybe_sr_ind) {
      return source_regions_[*maybe_sr_ind]->distance(r_loc);
    }

    auto comp_bin_dist = [this, &maybe_bin](const Ray& r) {
      double xl, xh, yl, yh;
      if (maybe_bin.has_value() == false) {
        xl = x_.front();
        xh = x_.back();
        yl = y_.front();
        yh = y_.back();
      } else {
        std::size_t i = *maybe_bin % this->nx();
        std::size_t j = *maybe_bin / this->nx();
        xl = x_[i];
        xh = x_[i + 1];
        yl = y_[j];
        yh = y_[j + 1];
      }

      auto comp_dist = [](double surf, double coord, double dir) {
        const double dist = (surf - coord) / dir;
        return dist < ABSOLUTE_TOLERANCE ? INF : dist;
      };

      return std::min(std::min(comp_dist(xl, r.origin.x, r.direction.x()),
                               comp_dist(xh, r.origin.x, r.direction.x())),
                      std::min(comp_dist(yl, r.origin.y, r.direction.y()),
                               comp_dist(yh, r.origin.y, r.direction.y())));
    };

    while (maybe_sr_ind.has_value() == false) {
      const double bin_dist = comp_bin_dist(r_loc);
      double smallest_sr_dist = INF;
      for (auto sr_ind : regions_[*maybe_bin]) {
        const double sr_dist = source_regions_[sr_ind]->distance(r_loc);
        if (sr_dist > ABSOLUTE_TOLERANCE && sr_dist < smallest_sr_dist)
          smallest_sr_dist = sr_dist;
      }

      const double min_dist = std::min(bin_dist, smallest_sr_dist);
      if (min_dist == INF) return INF;

      r_loc.origin += min_dist * r.direction;
      maybe_bin = this->locate_bin(r_loc);
      maybe_sr_ind = this->locate_ray(r_loc);
    }

    // Compute distance between r_loc and original r
    auto disp = r.origin - r_loc.origin;
    return disp.norm();
  }

 private:
  std::vector<std::shared_ptr<SourceRegion>> source_regions_;
  std::vector<double> x_, y_;  // Edges along x and y
  std::vector<std::vector<std::size_t>>
      regions_;  // List of region indices for an (x,y)
  BoundingBox bounding_box_;
  double area_;
  Type type_;
};

}  // namespace scarabee::geo

#endif
