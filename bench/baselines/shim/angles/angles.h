#pragma once
#include <cmath>

namespace angles
{
inline double normalize_angle(double angle) { return std::remainder(angle, 2 * 3.14159265358979323846); }
}  // namespace angles
