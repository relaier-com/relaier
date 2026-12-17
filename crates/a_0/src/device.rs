use base::{Error, Result};
use candle_core::Device;

/// A device picked by name.
pub trait FromDeviceStr: Sized {
    /// The device a name stands for: `cpu`, `metal` (Apple GPUs, feature `metal`) or `cuda`
    /// (NVIDIA GPUs, feature `cuda`), the GPUs optionally with an index, as in `cuda:1`; without
    /// one, GPU 0.
    ///
    /// A name that is none of these is an [`Error::Input`]; a GPU that is missing, or that this
    /// build was compiled without, an [`Error::Model`].
    ///
    /// ```
    /// use a_0::{Device, FromDeviceStr};
    ///
    /// assert!(Device::from_device_str("cpu").unwrap().is_cpu());
    /// assert!(Device::from_device_str("tpu").is_err());
    /// ```
    fn from_device_str(name: &str) -> Result<Self>;
}

impl FromDeviceStr for Device {
    fn from_device_str(name: &str) -> Result<Self> {
        let (kind, index) = match name.split_once(':') {
            Some((kind, index)) => {
                let index = index
                    .parse()
                    .map_err(|_| unknown(name, "the index after the colon is not a number"))?;
                (kind, Some(index))
            }
            None => (name, None),
        };
        match (kind, index) {
            ("cpu", None) => Ok(Device::Cpu),
            ("cpu", Some(_)) => Err(unknown(name, "the CPU has no index")),
            ("metal", index) => Device::new_metal(index.unwrap_or(0)).map_err(Error::model),
            ("cuda", index) => Device::new_cuda(index.unwrap_or(0)).map_err(Error::model),
            _ => Err(unknown(name, "not cpu, metal or cuda")),
        }
    }
}

fn unknown(name: &str, why: &str) -> Error {
    Error::Input(format!(
        "device {name:?}: {why} (cpu, metal, metal:N, cuda or cuda:N)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_names() {
        assert!(Device::from_device_str("cpu").unwrap().is_cpu());
        for name in ["", "tpu", "cpu:0", "cuda:", "cuda:x", "metal:-1", "CUDA"] {
            assert!(
                matches!(Device::from_device_str(name), Err(Error::Input(_))),
                "{name:?}"
            );
        }
    }

    #[test]
    fn gpus_need_their_feature() {
        if !cfg!(feature = "metal") {
            assert!(matches!(
                Device::from_device_str("metal"),
                Err(Error::Model(_))
            ));
        }
        if !cfg!(feature = "cuda") {
            assert!(matches!(
                Device::from_device_str("cuda:0"),
                Err(Error::Model(_))
            ));
        }
    }
}
