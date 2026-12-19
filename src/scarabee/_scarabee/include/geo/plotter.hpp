#ifndef SCARABEE_GEOMETRY_PLOTTER_H
#define SCARABEE_GEOMETRY_PLOTTER_H

#include <geo/geometry.hpp>

#include <ImApp/imapp.hpp>

#include <mutex>

namespace scarabee::geo {

class Plotter : public ImApp::Layer {
 public:
  Plotter(const Geometry* geom);

  void render() override final;

 private:
  void render_viewport();
  void render_controls();

  ImApp::Pixel get_color(const SourceRegion* sr);
  ImApp::Pixel get_random_color();

  Direction get_tracking_direction() const;
  Vertex get_start_position(uint64_t i) const;
  Direction get_comp_tracking_direction() const;
  Vertex get_comp_start_position(uint64_t j) const;

  void write_to_svg(std::string fname);

  void render_image();

  enum ColorBy : int {
    SourceRegionID = 0,
    UserID = 1,
    Material = 2,
    MaterialName = 3,
    None = 4
  };

  // Maps for colors from plotter.hpp
  const Geometry* geom_;
  std::map<std::uint32_t, ImApp::Pixel> cell_id_to_color;
  std::map<std::uint32_t, ImApp::Pixel> user_id_to_color;
  std::map<CrossSection*, ImApp::Pixel> material_id_to_color;
  std::map<std::string, ImApp::Pixel> material_name_to_color;
  ImApp::Image image;
  std::mutex create_color_mutex;
  int adjust_w_or_h;
  double height, width;  // Width of image in physical space ([cm]).
  double ox, oy;         // Plot origin
  double mx, my;         // Mouse position
  std::optional<std::size_t> msri{std::nullopt};  // Mouse source region index
  const SourceRegion* msr{nullptr};               // Mouse source region
  uint32_t mcell_inst;                            // Mouse cell instance
  CrossSection* mxs{nullptr};                     // Mouse CrossSection
  double dist_per_pixel;
  ImApp::Pixel background;
  ColorBy colorby;
  bool must_rerender;
  bool outline_boundaries;
};

}  // namespace scarabee::geo

#endif
