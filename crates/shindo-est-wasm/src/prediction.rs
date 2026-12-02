//! The predictions of one call, as JavaScript typed arrays.

use wasm_bindgen::prelude::wasm_bindgen;

use crate::columns::Columns;

/// The predictions of one call, one element per site in the order of the
/// sites. Each getter returns a new copy.
///
/// The predictions live in WebAssembly memory until `free()` is called, so a
/// caller that predicts repeatedly reads the arrays it needs and then frees
/// the prediction. The arrays already read stay usable after `free()`.
#[wasm_bindgen]
pub struct Prediction {
    columns: Columns,
}

impl Prediction {
    /// Wraps the columns of one call.
    #[must_use]
    pub(crate) fn new(columns: Columns) -> Self {
        Self { columns }
    }
}

#[wasm_bindgen]
impl Prediction {
    /// The number of sites.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn length(&self) -> usize {
        self.columns.status.len()
    }

    /// The status of each site: 0 for ok, 1 for out of scope, and 2 for an
    /// invalid input.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn status(&self) -> Vec<i32> {
        self.columns.status.clone()
    }

    /// The JMA intensity class of each site, 0 to 9, or -1 where the
    /// instrumental intensity is NaN.
    #[wasm_bindgen(getter, js_name = intensityClass)]
    #[must_use]
    pub fn intensity_class(&self) -> Vec<i32> {
        self.columns.intensity_class.clone()
    }

    /// The instrumental intensity after the hurdle rule, with the offset.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn instrumental(&self) -> Vec<f64> {
        self.columns.instrumental.clone()
    }

    /// The probability that each site is felt, with the offset applied.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn probability(&self) -> Vec<f64> {
        self.columns.probability.clone()
    }

    /// The regressor's instrumental intensity before the offset.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn regression(&self) -> Vec<f64> {
        self.columns.regression.clone()
    }
}
