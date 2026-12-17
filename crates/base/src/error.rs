/// What can go wrong while loading or running a model.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A series the models cannot read.
    #[error("input: {0}")]
    Input(String),
    /// A weights file that is missing, broken or not for this model.
    #[error("weights: {0}")]
    Weights(String),
    /// A failure inside a model.
    #[error("model: {0}")]
    Model(#[source] Box<dyn std::error::Error + Send + Sync>),
}

impl Error {
    /// Wrap a model's own error (e.g. candle's).
    pub fn model(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self::Model(error.into())
    }
}

pub type Result<T> = std::result::Result<T, Error>;
