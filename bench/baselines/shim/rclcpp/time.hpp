#pragma once
#include <cstdint>
#include <iomanip>  // filter_base.cpp gets std::setprecision from here

#include "rclcpp/duration.hpp"

using rcl_time_point_value_t = std::int64_t;
enum rcl_clock_type_t { RCL_ROS_TIME = 1, RCL_SYSTEM_TIME = 2 };

namespace rclcpp
{
class Time
{
public:
  explicit Time(std::int64_t ns = 0, rcl_clock_type_t = RCL_SYSTEM_TIME) : ns_(ns) {}
  Time(std::int32_t seconds, std::uint32_t nanoseconds, rcl_clock_type_t)
  : ns_(seconds * INT64_C(1000000000) + nanoseconds) {}

  std::int64_t nanoseconds() const { return ns_; }
  bool operator>(const Time & other) const { return ns_ > other.ns_; }
  Duration operator-(const Time & other) const { return Duration::from_nanoseconds(ns_ - other.ns_); }

private:
  std::int64_t ns_;
};
}  // namespace rclcpp
