//! Predictions as one array for each value, which JavaScript reads as typed
//! arrays.

use std::error::Error;
use std::fmt;

use shindo_est::{Hypocenter, InputError, IntensityClass, Options, Predictor, Site};

/// The class number of a site without an intensity.
const NO_INTENSITY_CLASS: i32 = -1;

/// The predictions of one call, one element per site in the order of the
/// sites.
#[derive(Clone, Debug, PartialEq)]
pub struct Columns {
    /// The status of each site: 0 for ok, 1 for out of scope, and 2 for an
    /// invalid input.
    pub status: Vec<i32>,
    /// The JMA intensity class of each site, 0 to 9, or -1 where the
    /// instrumental intensity is NaN.
    pub intensity_class: Vec<i32>,
    /// The instrumental intensity after the hurdle rule, with the offset.
    pub instrumental: Vec<f64>,
    /// The probability that the site is felt, with the offset applied.
    pub probability: Vec<f64>,
    /// The regressor's instrumental intensity before the offset.
    pub regression: Vec<f64>,
}

/// Why a call made no predictions.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub enum CallError {
    /// The site arrays have different lengths.
    DifferentLengths {
        /// The length of the latitudes.
        latitude: usize,
        /// The length of the longitudes.
        longitude: usize,
        /// The length of the ARVs.
        arv: usize,
    },
    /// The hypocenter or the offset is invalid.
    Input(InputError),
}

impl fmt::Display for CallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DifferentLengths {
                latitude,
                longitude,
                arv,
            } => write!(
                f,
                "site arrays differ in length: \
                 latitude {latitude}, longitude {longitude}, arv {arv}"
            ),
            Self::Input(error) => error.fmt(f),
        }
    }
}

impl Error for CallError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::DifferentLengths { .. } => None,
            Self::Input(error) => Some(error),
        }
    }
}

/// Predicts the intensity at each site with the default number of threads,
/// which is 1 on wasm32.
///
/// # Errors
///
/// Returns [`CallError::DifferentLengths`] when the site arrays differ in
/// length, and [`CallError::Input`] when the hypocenter or the offset is
/// invalid.
pub fn predict_columns(
    predictor: &Predictor,
    hypocenter: &Hypocenter,
    latitude: &[f64],
    longitude: &[f64],
    arv: &[f64],
    offset: f64,
) -> Result<Columns, CallError> {
    if latitude.len() != longitude.len() || latitude.len() != arv.len() {
        return Err(CallError::DifferentLengths {
            latitude: latitude.len(),
            longitude: longitude.len(),
            arv: arv.len(),
        });
    }
    let sites: Vec<Site> = latitude
        .iter()
        .zip(longitude)
        .zip(arv)
        .map(|((&latitude, &longitude), &arv)| Site {
            latitude,
            longitude,
            arv,
            station_term: 0.0,
        })
        .collect();
    let options = Options::default().with_offset(offset);
    let results = predictor
        .predict(hypocenter, &sites, &options)
        .map_err(CallError::Input)?;
    Ok(Columns {
        status: results.iter().map(|result| result.status as i32).collect(),
        intensity_class: results
            .iter()
            .map(|result| {
                IntensityClass::from_instrumental(result.instrumental)
                    .map_or(NO_INTENSITY_CLASS, |class| class as i32)
            })
            .collect(),
        instrumental: results.iter().map(|result| result.instrumental).collect(),
        probability: results.iter().map(|result| result.probability).collect(),
        regression: results.iter().map(|result| result.regression).collect(),
    })
}

#[cfg(test)]
mod tests {
    use shindo_est::{Hypocenter, ModelBundle, Options, PointResult, Predictor, Site};

    use super::CallError;

    const MODEL: &[u8] = include_bytes!("../../../tests/fixtures/bundle/model.bin");

    const HYPOCENTER: Hypocenter = Hypocenter {
        latitude: 35.02,
        longitude: 140.02,
        depth: 80.0,
        magnitude: 6.5,
    };

    const LATITUDE: [f64; 3] = [35.02, 35.02, 35.1];
    const LONGITUDE: [f64; 3] = [140.02, 140.17, 140.1];
    const ARV: [f64; 3] = [1.0, 2.0, 0.0];

    fn bundle() -> ModelBundle {
        ModelBundle::from_bytes(MODEL).expect("the fixture is a model file")
    }

    fn core_results(predictor: &Predictor, offset: f64) -> Vec<PointResult> {
        let sites: Vec<Site> = LATITUDE
            .iter()
            .zip(&LONGITUDE)
            .zip(&ARV)
            .map(|((&latitude, &longitude), &arv)| Site {
                latitude,
                longitude,
                arv,
                station_term: 0.0,
            })
            .collect();
        let options = Options::default().with_offset(offset);
        predictor
            .predict(&HYPOCENTER, &sites, &options)
            .expect("the hypocenter is valid")
    }

    #[test]
    fn predict_columns_matches_the_core() {
        let bundle = bundle();
        let predictor = bundle.predictor();
        let columns =
            super::predict_columns(predictor, &HYPOCENTER, &LATITUDE, &LONGITUDE, &ARV, 0.0)
                .expect("the sites and the hypocenter are valid");
        let expected = core_results(predictor, 0.0);
        assert_eq!(columns.status.len(), expected.len());
        let valid_results = expected.iter().take(2).enumerate();
        for (index, result) in valid_results {
            assert_eq!(columns.status[index], result.status as i32);
            assert_eq!(
                columns.instrumental[index].to_bits(),
                result.instrumental.to_bits()
            );
            assert_eq!(
                columns.probability[index].to_bits(),
                result.probability.to_bits()
            );
            assert_eq!(
                columns.regression[index].to_bits(),
                result.regression.to_bits()
            );
        }
        assert_eq!(columns.intensity_class[..2], [4, 4]);
    }

    #[test]
    fn predict_columns_marks_nan_classes() {
        let bundle = bundle();
        let columns = super::predict_columns(
            bundle.predictor(),
            &HYPOCENTER,
            &LATITUDE,
            &LONGITUDE,
            &ARV,
            0.0,
        )
        .expect("invalid sites are reported in the status, not as an error");
        assert_eq!(columns.status[2], 2);
        assert_eq!(columns.intensity_class[2], -1);
        assert!(
            columns.instrumental[2].is_nan(),
            "a site with an ARV of 0 is invalid, got {}",
            columns.instrumental[2]
        );
        assert!(
            columns.probability[2].is_nan(),
            "a site with an ARV of 0 is invalid, got {}",
            columns.probability[2]
        );
        assert!(
            columns.regression[2].is_nan(),
            "a site with an ARV of 0 is invalid, got {}",
            columns.regression[2]
        );
    }

    #[test]
    fn predict_columns_rejects_arrays_of_different_lengths() {
        let bundle = bundle();
        let error = super::predict_columns(
            bundle.predictor(),
            &HYPOCENTER,
            &LATITUDE,
            &LONGITUDE[..2],
            &ARV,
            0.0,
        )
        .expect_err("the longitudes are shorter than the other arrays");
        assert!(
            matches!(
                error,
                CallError::DifferentLengths {
                    latitude: 3,
                    longitude: 2,
                    arv: 3
                }
            ),
            "expected the lengths 3, 2, and 3, got {error:?}"
        );
        assert_eq!(
            error.to_string(),
            "site arrays differ in length: latitude 3, longitude 2, arv 3"
        );
    }

    #[test]
    fn predict_columns_reports_an_invalid_hypocenter() {
        let bundle = bundle();
        let hypocenter = Hypocenter {
            latitude: 91.0,
            ..HYPOCENTER
        };
        let error = super::predict_columns(
            bundle.predictor(),
            &hypocenter,
            &LATITUDE,
            &LONGITUDE,
            &ARV,
            0.0,
        )
        .expect_err("a latitude of 91 degrees is invalid");
        assert!(
            matches!(error, CallError::Input(_)),
            "a latitude of 91 degrees is an input error, got {error:?}"
        );
    }

    #[test]
    fn predict_columns_passes_the_offset() {
        let bundle = bundle();
        let predictor = bundle.predictor();
        let columns =
            super::predict_columns(predictor, &HYPOCENTER, &LATITUDE, &LONGITUDE, &ARV, 0.2)
                .expect("the sites and the hypocenter are valid");
        let expected = core_results(predictor, 0.2);
        let unshifted = core_results(predictor, 0.0);
        assert_ne!(
            expected[0].instrumental.to_bits(),
            unshifted[0].instrumental.to_bits()
        );
        let valid_results = expected.iter().take(2).enumerate();
        for (index, result) in valid_results {
            assert_eq!(
                columns.instrumental[index].to_bits(),
                result.instrumental.to_bits()
            );
        }
    }
}
