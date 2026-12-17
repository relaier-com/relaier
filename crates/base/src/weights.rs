use std::path::PathBuf;

/// Where a model's weights come from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Weights {
    /// A local file.
    Path(PathBuf),
    /// A file in a model repository on the Hugging Face Hub, downloaded into (or read from) the
    /// Hugging Face cache.
    Hf(HfRef),
}

/// A file in a model repository on the Hugging Face Hub.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRef {
    /// `owner/name`, e.g. `relaier/a_0-v1`.
    pub repo: String,
    /// The file's path in the repository, e.g. `a_0-v1.safetensors`.
    pub file: String,
    /// A branch, tag or commit; `None` is `main`.
    pub revision: Option<String>,
}
