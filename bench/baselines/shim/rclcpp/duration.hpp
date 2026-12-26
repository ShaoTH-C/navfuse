#pragma once
#include <cstdint>

namespace rclcpp
{
class Duration
{
public:
  Duration(std::int32_t seconds, std::uint32_t nanoseconds) : ns_(seconds * INT64_C(1000000000) + nanoseconds) {}
  static Duration from_nanoseconds(std::int64_t ns)
  {
    Duration d(0, 0u);
    d.ns_ = ns;
    return d;
  }
  static Duration from_seconds(double seconds) { return from_nanoseconds(static_cast<std::int64_t>(seconds * 1e9)); }

  std::int64_t nanoseconds() const { return ns_; }
  bool operator>(const Duration & other) const { return ns_ > other.ns_; }
  bool operator>=(const Duration & other) const { return ns_ >= other.ns_; }

private:
  std::int64_t ns_;
};
}  // namespace rclcpp
