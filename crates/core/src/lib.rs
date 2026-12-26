//! Planar tracks for ground robots from odometry, GNSS fixes and external poses.

#![allow(clippy::needless_range_loop)]

pub mod filter;
pub mod init;
mod input;
mod mat;
pub mod se2;
pub mod smooth;
#[cfg(test)]
mod testing;
pub mod tridiag;

pub use filter::{filter, Event, Filter, FilterConfig, Filtered, FixUse};
pub use input::{Config, Error, Gnss, GnssModel, Odometry, Poses};
pub use smooth::{smooth, Smoothed};
