// the unmodified EKF of robot_localization behind the interface of rl_planar.cpp, plus the same RTS pass
#include <array>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <vector>

#include "Eigen/Dense"
#include "rclcpp/time.hpp"
#include "robot_localization/ekf.hpp"
#include "robot_localization/filter_common.hpp"
#include "robot_localization/measurement.hpp"

using namespace robot_localization;

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

namespace
{
using Vector8 = Eigen::Matrix<double, 8, 1>;
using Matrix8 = Eigen::Matrix<double, 8, 8>;

const std::array<int, 8> PLANAR = {StateMemberX, StateMemberY, StateMemberYaw, StateMemberVx,
                                   StateMemberVy, StateMemberVyaw, StateMemberAx, StateMemberAy};
const int YAW = 2;

struct Step
{
  Vector8 x, predicted;
  Matrix8 P, predicted_P, F;
  bool moved;
};

class Filter : public Ekf
{
public:
  Filter(const double * x0, const double * P0, const double * Q) : yaw_(x0[YAW]), folded_(x0[YAW])
  {
    for (int i = 0; i < 8; i++) {
      state_(PLANAR[i]) = x0[i];
      estimate_error_covariance_(PLANAR[i], PLANAR[i]) = P0[i];
      process_noise_covariance_(PLANAR[i], PLANAR[i]) = Q[i];
    }
  }

  void predict(const rclcpp::Time & time, const rclcpp::Duration & delta) override
  {
    Ekf::predict(time, delta);
    step.moved = true;
    step.predicted = planar_state();
    step.predicted_P = estimate_error_covariance_(PLANAR, PLANAR);
    step.F = transfer_function_jacobian_(PLANAR, PLANAR);
  }

  const Step & corrected()
  {
    step.x = planar_state();
    step.P = estimate_error_covariance_(PLANAR, PLANAR);
    return step;
  }

  Step step;
  bool accepted = true;

protected:
  bool checkMahalanobisThreshold(const Eigen::VectorXd & r, const Eigen::MatrixXd & S_inverse, double sigmas) override
  {
    return accepted = Ekf::checkMahalanobisThreshold(r, S_inverse, sigmas);
  }

  // the core folds yaw into one circle, the smoother needs the whole turn of every step
  void wrapStateAngles() override
  {
    yaw_ += state_(StateMemberYaw) - folded_;
    Ekf::wrapStateAngles();
    folded_ = state_(StateMemberYaw);
  }

private:
  Vector8 planar_state() const
  {
    Vector8 x = state_(PLANAR);
    x(YAW) = yaw_;
    return x;
  }

  double yaw_, folded_;
};

// what prepareTwist and preparePose of ros_filter.cpp enqueue with identity transforms, forceTwoD included
Measurement message(std::initializer_list<int> members, std::initializer_list<double> variances)
{
  Measurement m;
  m.measurement_ = Eigen::VectorXd::Zero(STATE_SIZE);
  m.covariance_ = Eigen::MatrixXd::Zero(STATE_SIZE, STATE_SIZE);
  m.update_vector_.assign(STATE_SIZE, false);
  auto variance = variances.begin();
  for (int i : members) {
    m.covariance_(i, i) = *variance++;
    m.update_vector_[i] = true;
  }
  for (int i : {StateMemberZ, StateMemberRoll, StateMemberPitch, StateMemberVz, StateMemberVroll, StateMemberVpitch,
                StateMemberAz}) {
    m.covariance_(i, i) = 1e-6;
    m.update_vector_[i] = true;
  }
  return m;
}
}  // namespace

extern "C" EXPORT int run(
  const double * ev, int n, const double * x0, const double * P0, const double * Q, const double * Rt,
  double wz_imu_var, double Rg, double gate_g, double gate_t, double * outf, double * outs)
{
  Measurement wheels = message({StateMemberVx, StateMemberVy, StateMemberVyaw}, {Rt[0], Rt[1], Rt[2]});
  Measurement gyro = message({StateMemberVyaw}, {wz_imu_var});
  Measurement fix = message({StateMemberX, StateMemberY}, {Rg, Rg});
  wheels.mahalanobis_thresh_ = gate_t;
  fix.mahalanobis_thresh_ = gate_g;

  Filter filter(x0, P0, Q);
  std::vector<Step> steps;
  steps.reserve(n);
  int rejected = 0;
  for (int k = 0; k < n; k++) {
    const double * e = ev + 5 * k;
    const rclcpp::Time stamp(std::llround((e[0] - ev[0]) * 1e9), RCL_ROS_TIME);
    wheels.time_ = gyro.time_ = fix.time_ = stamp;
    filter.step.moved = false;
    if (e[1] == 0) {
      wheels.measurement_(StateMemberVx) = e[2];
      wheels.measurement_(StateMemberVy) = e[3];
      wheels.measurement_(StateMemberVyaw) = gyro.measurement_(StateMemberVyaw) = e[4];
      filter.processMeasurement(wheels);
      if (wz_imu_var > 0) filter.processMeasurement(gyro);
    } else {
      fix.measurement_(StateMemberX) = e[2];
      fix.measurement_(StateMemberY) = e[3];
      filter.processMeasurement(fix);
      rejected += !filter.accepted;
    }
    steps.push_back(filter.corrected());
    Eigen::Map<Eigen::Vector2d>(outf + 2 * k) = steps[k].x.head<2>();
  }

  Vector8 smoothed = steps[n - 1].x;
  for (int k = n - 1; k >= 0; k--) {
    if (k < n - 1 && steps[k + 1].moved) {
      const Step & next = steps[k + 1];
      const Matrix8 gain = steps[k].P * next.F.transpose() * next.predicted_P.inverse();
      smoothed = steps[k].x + gain * (smoothed - next.predicted);
      if (!smoothed.allFinite()) return -1;
    }
    Eigen::Map<Eigen::Vector2d>(outs + 2 * k) = smoothed.head<2>();
  }
  return rejected;
}
