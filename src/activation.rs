//! Activation (transfer) functions used by artificial neural networks:
//! ISRU, ISRLU, ReLU, sigmoid, and softplus.
//!
//! See <https://en.wikipedia.org/wiki/Activation_function> for background.

/// Default `α` hyperparameter for [`isru`] and [`isrlu`].
///
/// With `α = 1.0`, [`isru`] saturates at `±1.0` and [`isrlu`] saturates at `-1.0` for negative
/// inputs.
pub const DEFAULT_ALPHA: f32 = 1.0;

/// Inverse Square Root Unit (ISRU): `x / sqrt(1 + α * x²)`.
///
/// ISRU is a computationally efficient bounded activation similar in shape to `tanh` and sigmoid.
/// The hyperparameter `α` controls the saturation limits `±1 / sqrt(α)`; `α = 0.0` is the
/// identity function.
///
/// See Carlile et al. (2017), <https://arxiv.org/pdf/1710.09967.pdf>.
///
/// # Examples
///
/// ```
/// use fluffy_penguin::activation::{isru, DEFAULT_ALPHA};
///
/// assert_eq!(isru(0.0, DEFAULT_ALPHA), 0.0);
/// assert!((isru(1e25, DEFAULT_ALPHA) - 1.0).abs() < 1e-5);
/// assert!((isru(-1e25, DEFAULT_ALPHA) + 1.0).abs() < 1e-5);
/// ```
pub fn isru(x: f32, alpha: f32) -> f32 {
    // α = ±0 is the identity (and keeps 1/√-0 = -inf from flipping infinities).
    if alpha == 0.0 {
        return x;
    }
    // In f64, `α·x²` can't overflow for any finite f32, so huge inputs saturate instead of
    // collapsing to 0 or NaN. ±inf maps to the limit.
    let (x, alpha) = (f64::from(x), f64::from(alpha));
    if x.is_infinite() {
        return (x.signum() / alpha.sqrt()) as f32;
    }
    (x / (1.0 + alpha * x * x).sqrt()) as f32
}

/// Inverse Square Root Linear Unit (ISRLU).
///
/// Returns `x` for `x >= 0.0` and [`isru(x, alpha)`](isru) for `x < 0.0`, saturating at
/// `-1 / sqrt(α)` for negative inputs.
///
/// See Carlile et al. (2017), <https://arxiv.org/pdf/1710.09967.pdf>, and Klambauer et al.
/// (2017), <https://arxiv.org/abs/1706.02515>.
///
/// # Examples
///
/// ```
/// use fluffy_penguin::activation::{isrlu, DEFAULT_ALPHA};
///
/// assert_eq!(isrlu(2.5, DEFAULT_ALPHA), 2.5);
/// assert!((isrlu(-1e25, DEFAULT_ALPHA) + 1.0).abs() < 1e-5);
/// ```
pub fn isrlu(x: f32, alpha: f32) -> f32 {
    if x < 0.0 { isru(x, alpha) } else { x }
}

/// Rectified Linear Unit (ReLU): `max(0.0, x)`.
///
/// # Examples
///
/// ```
/// use fluffy_penguin::activation::relu;
///
/// assert_eq!(relu(1.5), 1.5);
/// assert_eq!(relu(-3.0), 0.0);
/// ```
pub fn relu(x: f32) -> f32 {
    if x < 0.0 { 0.0 } else { x }
}

/// Smooth approximation to [`relu`]: `ln(1 + exp(x))`.
pub fn softplus(x: f32) -> f32 {
    (1.0_f32 + x.exp()).ln()
}

/// Logistic sigmoid activation: `1 / (1 + exp(-x))`, mapping real inputs into `(0, 1)`.
///
/// # Examples
///
/// ```
/// use fluffy_penguin::activation::sigmoid;
///
/// assert_eq!(sigmoid(0.0), 0.5);
/// ```
pub fn sigmoid(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}
