use crate::{Error, Result};

/// A multivariate time series: channels of equal length, oldest step first. A value that is not
/// finite (NaN, infinity) means "no data".
#[derive(Debug, Clone)]
pub struct Series {
    channels: Vec<Vec<f32>>,
}

impl Series {
    /// Needs at least one channel and one step, and channels of equal length.
    pub fn new(channels: Vec<Vec<f32>>) -> Result<Self> {
        let length = channels.first().map_or(0, Vec::len);
        if length == 0 {
            return Err(Error::Input(
                "a series needs at least one channel and one step".into(),
            ));
        }
        if let Some(i) = channels.iter().position(|c| c.len() != length) {
            return Err(Error::Input(format!(
                "channel {i} has {} steps, channel 0 has {length}",
                channels[i].len()
            )));
        }
        Ok(Self { channels })
    }

    pub fn channels(&self) -> &[Vec<f32>] {
        &self.channels
    }

    /// Time steps per channel.
    pub fn steps(&self) -> usize {
        self.channels[0].len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_empty_and_ragged_series() {
        assert!(Series::new(vec![]).is_err());
        assert!(Series::new(vec![vec![]]).is_err());
        assert!(Series::new(vec![vec![1.0, 2.0], vec![1.0]]).is_err());
        assert_eq!(Series::new(vec![vec![1.0, f32::NAN]]).unwrap().steps(), 2);
    }
}
