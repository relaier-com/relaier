/// The median and the spread of a channel's finite values, as `justin.a_0.model.robust_scale`:
/// spread = max(1.4826 * MAD, 0.5 * SD), so a spiky channel is not blown up; a constant one gets 1.
/// A channel without data gives (0, 1).
pub fn robust_scale(values: &[f32]) -> (f32, f32) {
    let mut finite: Vec<f32> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if finite.is_empty() {
        return (0.0, 1.0);
    }
    let n = finite.len() as f64;
    let mean = finite.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let variance = finite
        .iter()
        .map(|&x| (f64::from(x) - mean).powi(2))
        .sum::<f64>()
        / n;
    let center = median(&mut finite);
    let mut distances: Vec<f32> = finite.iter().map(|x| (x - center).abs()).collect();
    let spread = (1.4826 * median(&mut distances)).max((0.5 * variance.sqrt()) as f32);
    let usable = spread.is_finite() && spread > 1e-6;
    (center, if usable { spread } else { 1.0 })
}

/// The lower of the two middle values for an even count, as PyTorch.
fn median(values: &mut [f32]) -> f32 {
    let middle = (values.len() - 1) / 2;
    *values.select_nth_unstable_by(middle, f32::total_cmp).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_missing_values_and_takes_the_lower_median() {
        let (center, spread) = robust_scale(&[f32::NAN, 4.0, 1.0, 2.0, 3.0]);
        assert_eq!(center, 2.0);
        assert!((spread - 1.4826).abs() < 1e-6);
    }

    #[test]
    fn constant_and_empty_channels_get_spread_one() {
        assert_eq!(robust_scale(&[5.0; 4]), (5.0, 1.0));
        assert_eq!(robust_scale(&[f32::NAN; 4]), (0.0, 1.0));
    }
}
