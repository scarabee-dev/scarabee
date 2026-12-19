#ifndef SCARABEE_GEO_CONSTANTS_H
#define SCARABEE_GEO_CONSTANTS_H

#include <numbers>

namespace scarabee::geo {

constexpr double ABSOLUTE_TOLERANCE{1.E-10};
constexpr double RELATIVE_TOLERANCE{1.E-10};
constexpr double ANGULAR_TOLERANCE{1.E-12};
constexpr double PI{std::numbers::pi};
constexpr double TWO_PI{2. * std::numbers::pi};

}  // namespace scarabee::geo

#endif
