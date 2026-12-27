//! The interfaces to the models (a_0, later a_1 and so on): the [`Series`] they read and the traits
//! they implement. Holds no model code and does not depend on candle.

mod error;
mod scores;
mod series;
mod weights;

pub use error::{Error, Result};
pub use scores::Scores;
pub use series::Series;
pub use weights::{HfRef, Weights};

/// A model that says *where* a series is anomalous.
pub trait AnomalyDetector: Send + Sync {
    /// The model's name and version, e.g. `a_0-v1`.
    fn name(&self) -> &str;

    /// One anomaly score per time step, over all channels together.
    fn detect(&self, series: &Series) -> Result<Scores>;
}
