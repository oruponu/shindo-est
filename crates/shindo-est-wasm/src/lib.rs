//! JavaScript bindings of shindo-est for WebAssembly.
//!
//! The functions only convert between JavaScript values and the core's
//! types, so that the predictions are those of [`shindo_est::Predictor`].

mod columns;
mod label;
mod model;
mod prediction;

pub use label::intensity_label;
pub use model::Model;
pub use prediction::Prediction;
