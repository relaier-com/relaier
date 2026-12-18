//! All models in one crate, behind the interfaces of [`base`]. So far: [`a_0`], which says where a
//! series is anomalous.

pub use a_0;
pub use base::{AnomalyDetector, Error, HfRef, Result, Scores, Series, Weights};
