#ifndef SCARABEE_GEO_SVG_H
#define SCARABEE_GEO_SVG_H

#include <geo/wire.hpp>
#include <geo/face.hpp>

#include <fstream>
#include <optional>
#include <sstream>
#include <string>

namespace scarabee::geo {

struct SVGStyle {
  std::optional<std::string> fill = "none";
  std::optional<std::string> stroke = "black";
  std::optional<double> stroke_width = 0.25;
};

class SVGExporter {
 public:
  SVGExporter()
      : bounding_box_(std::nullopt),
        default_style_(),
        background_color_("white"),
        components_() {}

  SVGStyle& default_style() { return default_style_; }
  const SVGStyle& default_style() const { return default_style_; }

  std::string& background_color() { return background_color_; }
  const std::string& background_color() const { return background_color_; }

  std::size_t size() const { return components_.size(); }
  void clear() {
    components_.clear();
    bounding_box_ = std::nullopt;
  }

  void add_component(const Edge& edge,
                     std::optional<SVGStyle> style = std::nullopt) {
    // First, update bounding box
    auto get_bb = [](const auto& e) { return e.bounding_box(); };
    if (bounding_box_) {
      bounding_box_->expand(std::visit(get_bb, edge));
    } else {
      bounding_box_ = std::visit(get_bb, edge);
    }

    // If sytle wasn't provided, use default
    if (style.has_value() == false) style = default_style_;
    style->fill = "none";  // Always use a none fill for just an edge

    // Start the component path at the start point
    std::stringstream comp;
    comp << "<path d=\"";
    this->write_path(comp, {edge});
    comp << "\" ";

    // We don't close the path for a single edge

    add_style_components(comp, *style);
    comp << " />";

    // Save to components list
    components_.emplace_back();
    components_.back() = comp.str();
  }

  void add_component(const Wire& wire,
                     std::optional<SVGStyle> style = std::nullopt) {
    // First, update bounding box
    if (bounding_box_) {
      bounding_box_->expand(wire.bounding_box());
    } else {
      bounding_box_ = wire.bounding_box();
    }

    // If sytle wasn't provided, use default
    if (style.has_value() == false) style = default_style_;

    // Start the component path at the start point
    std::stringstream comp;
    comp << "<path d=\"";
    this->write_path(comp, wire.edges());

    // Finish by closing path (Z) and giving draw parameters
    comp << "Z\" ";
    add_style_components(comp, *style);
    comp << " />";

    // Save to components list
    components_.emplace_back();
    components_.back() = comp.str();
  }

  void add_component(const Face& face,
                     std::optional<SVGStyle> style = std::nullopt) {
    // First, update bounding box
    if (bounding_box_) {
      bounding_box_->expand(face.bounding_box());
    } else {
      bounding_box_ = face.bounding_box();
    }

    // If sytle wasn't provided, use default
    if (style.has_value() == false) style = default_style_;

    // Start the component path at the start point
    std::stringstream comp;
    comp << "<path d=\"";
    this->write_path(comp, face.outer_wire().edges());
    if (face.inner_wire()) this->write_path(comp, face.inner_wire()->edges());

    // Finish by closing path (Z) and giving draw parameters
    comp << "Z\" ";
    add_style_components(comp, *style);
    if (face.inner_wire()) comp << "fill-rule=\"evenodd\"";
    comp << " />";

    // Save to components list
    components_.emplace_back();
    components_.back() = comp.str();
  }

  void write_to_file(const std::string& fname) const {
    if (components_.empty()) {
      const auto mssg = "Cannot generate SVG. No components have been added.";
      spdlog::error(mssg);
      throw ScarabeeException(mssg);
    }

    std::ofstream svg(fname);

    // Compute inital width and height
    double xmin = bounding_box_->low.x;
    double xmax = bounding_box_->high.x;
    double ymin = bounding_box_->low.y;
    double ymax = bounding_box_->high.y;
    double width = xmax - xmin;
    double height = ymax - ymin;

    // Compute a margin for each side, which is 10% of average width/height
    const double xmarg = 0.1 * width;
    const double ymarg = 0.1 * height;

    // Update min/max and width and height for margin
    xmin -= xmarg;
    xmax += xmarg;
    ymin -= ymarg;
    ymax += ymarg;
    width = xmax - xmin;
    height = ymax - ymin;

    // Compute pixel size. Target width is 800 pixels
    int width_px = 800;
    int height_px =
        static_cast<int>(static_cast<double>(width_px) * (height / width));

    // Open the SVG
    svg << "<svg width=\"" << width_px << "\" height=\"" << height_px
        << "\" viewBox=\"" << xmin << " " << ymin << " " << width << " "
        << height << "\" xmlns=\"http://www.w3.org/2000/svg\" >" << std::endl;

    // White background rectanble
    svg << "  <rect x=\"" << xmin << "\" y=\"" << ymin << "\" width=\"" << width
        << "\" height=\"" << height << "\" fill=\"" << this->background_color()
        << "\"/>" << std::endl;

    // We use a transformation so y goes up !
    svg << "  <g transform=\"translate(0, " << ymin + ymax
        << ") scale(1, -1)\">" << std::endl;

    // Write all components
    for (const auto& comp : components_) {
      svg << "    " << comp << std::endl;
    }

    // Close the transformation
    svg << "  </g>" << std::endl;
    // Close the SVG
    svg << "</svg>" << std::endl;
  }

 private:
  std::optional<BoundingBox> bounding_box_;
  SVGStyle default_style_;
  std::string background_color_;
  std::vector<std::string> components_;

  void write_path(std::ostream& comp, const std::vector<Edge>& edges) {
    // Helper to get start Vertex of an Edge that IS NOT a Circle
    auto get_start = [](const Edge& e) -> Vertex {
      if (std::holds_alternative<Segment>(e)) {
        return std::get<Segment>(e).start;
      } else {
        return std::get<Arc>(e).start();
      }
    };

    // Start writing the path
    comp << "M ";
    Vertex start(0., 0.);
    if (std::holds_alternative<Circle>(edges.front())) {
      const Circle& circ = std::get<Circle>(edges.front());
      start =
          Vertex(circ.center.x + circ.radius, circ.center.y);  // Start at phi=0
    } else {
      start = get_start(edges.front());
    }
    comp << start.x << " " << start.y << " ";

    // Add all edges
    for (const auto& edge : edges) {
      if (std::holds_alternative<Segment>(edge)) {
        const Segment& seg = std::get<Segment>(edge);
        comp << "L " << seg.end.x << " " << seg.end.y << " ";
      } else if (std::holds_alternative<Arc>(edge)) {
        const Arc& arc = std::get<Arc>(edge);
        const Vertex arc_end = arc.end();
        // large_arc_flag = 0 for arc smaller than 180 deg, and 1 for greater
        // than 180
        const int large_arc_flag =
            std::abs(arc.phi_end - arc.phi_start) <= std::numbers::pi ? 0 : 1;
        // sweep_flag = 0 for counterclockwise, 1 for clockwise. HOWEVER, this
        // assumes the standard SVG coordinate system where y goes down ! We
        // therefore inverse the logic, so 0 is clockwise, and 1 is
        // counterclockwise
        const int sweep_flag = arc.phi_end > arc.phi_start ? 1 : 0;
        comp << "A " << arc.radius << " " << arc.radius << " 0 "
             << large_arc_flag << " " << sweep_flag << " " << arc_end.x << " "
             << arc_end.y << " ";
      } else {
        // Draw circle as two arcs
        const Circle& circ = std::get<Circle>(edge);
        comp << "A " << circ.radius << " " << circ.radius << " 0 1 0 "
             << circ.center.x - circ.radius << " " << circ.center.y << " ";
        comp << "A " << circ.radius << " " << circ.radius << " 0 1 0 "
             << circ.center.x + circ.radius << " " << circ.center.y << " ";
      }
    }
  }

  void add_style_components(std::stringstream& c, const SVGStyle& style) const {
    if (style.fill) {
      c << "fill=\"" << *style.fill << "\" ";
    }
    if (style.stroke) {
      c << "stroke=\"" << *style.stroke << "\" ";
    }
    if (style.stroke_width) {
      c << "stroke-width=\"" << *style.stroke_width << "\" ";
    }
  }
};

}  // namespace scarabee::geo

#endif
