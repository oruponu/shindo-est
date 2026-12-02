//! A model file opened from JavaScript.

use shindo_est::{Hypocenter, ModelBundle};
use wasm_bindgen::prelude::{JsError, wasm_bindgen};

use crate::columns;
use crate::prediction::Prediction;

/// A model file opened for prediction.
///
/// The model lives in WebAssembly memory until `free()` is called, which a
/// caller does when it no longer predicts with it, as when another model file
/// is opened.
#[wasm_bindgen]
pub struct Model {
    bundle: ModelBundle,
}

#[wasm_bindgen]
impl Model {
    /// Opens a model file from its bytes.
    ///
    /// # Errors
    ///
    /// Throws an `Error` describing why the bytes are not a model file.
    #[wasm_bindgen(js_name = fromBytes)]
    pub fn from_bytes(bytes: &[u8]) -> Result<Model, JsError> {
        ModelBundle::from_bytes(bytes)
            .map(|bundle| Model { bundle })
            .map_err(|error| JsError::new(&error.to_string()))
    }

    /// The model ID from the manifest.
    #[wasm_bindgen(getter, js_name = modelId)]
    #[must_use]
    pub fn model_id(&self) -> String {
        self.bundle.manifest().model_id().to_owned()
    }

    /// The manifest in its canonical text form.
    #[wasm_bindgen(getter)]
    #[must_use]
    pub fn manifest(&self) -> String {
        self.bundle.manifest().to_string()
    }

    /// Predicts the JMA instrumental seismic intensity at each site.
    ///
    /// A site with an invalid latitude, longitude, or ARV gets status 2, and
    /// a call out of scope, as with an unknown depth or magnitude (NaN),
    /// gives status 1 to its valid sites.
    ///
    /// # Errors
    ///
    /// Throws an `Error` when the site arrays differ in length or the
    /// hypocenter or the offset is invalid.
    #[expect(
        clippy::too_many_arguments,
        reason = "JavaScript passes the hypocenter and the site columns as plain values"
    )]
    pub fn predict(
        &self,
        latitude: f64,
        longitude: f64,
        depth: f64,
        magnitude: f64,
        #[wasm_bindgen(js_name = siteLatitude)] site_latitude: &[f64],
        #[wasm_bindgen(js_name = siteLongitude)] site_longitude: &[f64],
        #[wasm_bindgen(js_name = siteArv)] site_arv: &[f64],
        offset: f64,
    ) -> Result<Prediction, JsError> {
        let hypocenter = Hypocenter {
            latitude,
            longitude,
            depth,
            magnitude,
        };
        columns::predict_columns(
            self.bundle.predictor(),
            &hypocenter,
            site_latitude,
            site_longitude,
            site_arv,
            offset,
        )
        .map(Prediction::new)
        .map_err(|error| JsError::new(&error.to_string()))
    }
}
