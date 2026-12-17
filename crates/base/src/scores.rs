/// One anomaly logit per time step of the series.
#[derive(Debug, Clone, PartialEq)]
pub struct Scores {
    pub logits: Vec<f32>,
}

impl Scores {
    /// The logits through a sigmoid: 0 to 1, but only as calibrated as the model is.
    pub fn probabilities(&self) -> Vec<f32> {
        self.logits
            .iter()
            .map(|x| 1.0 / (1.0 + (-x).exp()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_are_the_sigmoid_of_the_logits() {
        let scores = Scores {
            logits: vec![0.0, f32::INFINITY, f32::NEG_INFINITY],
        };
        assert_eq!(scores.probabilities(), [0.5, 1.0, 0.0]);
    }
}
