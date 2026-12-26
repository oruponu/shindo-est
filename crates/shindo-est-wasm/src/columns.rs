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
        /// The length of the station terms.
        station_term: usize,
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
                station_term,
            } => write!(
                f,
                "site arrays differ in length: latitude {latitude}, \
                 longitude {longitude}, arv {arv}, station term {station_term}"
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
    station_term: &[f64],
    offset: f64,
) -> Result<Columns, CallError> {
    let length = latitude.len();
    if longitude.len() != length || arv.len() != length || station_term.len() != length {
        return Err(CallError::DifferentLengths {
            latitude: length,
            longitude: longitude.len(),
            arv: arv.len(),
            station_term: station_term.len(),
        });
    }
    let sites: Vec<Site> = latitude
        .iter()
        .zip(longitude)
        .zip(arv)
        .zip(station_term)
        .map(|(((&latitude, &longitude), &arv), &station_term)| Site {
            latitude,
            longitude,
            arv,
            station_term,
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

    use super::{CallError, Columns};

    /// A model that takes the ARV.
    const MODEL: &[u8] = include_bytes!("../../../tests/fixtures/bundle/model.bin");
    /// A model that takes the station term.
    const STATION_TERM_MODEL: &[u8] =
        include_bytes!("../../../tests/fixtures/station-term-bundle/model.bin");

    const HYPOCENTER: Hypocenter = Hypocenter {
        latitude: 35.02,
        longitude: 140.02,
        depth: 80.0,
        magnitude: 6.5,
    };

    const LATITUDE: [f64; 3] = [35.02, 35.02, 35.1];
    const LONGITUDE: [f64; 3] = [140.02, 140.17, 140.1];
    const ARV: [f64; 3] = [1.0, 2.0, 0.0];
    const STATION_TERM: [f64; 3] = [0.4, -0.3, 0.0];
    const NO_STATION_TERM: [f64; 3] = [0.0; 3];

    fn bundle() -> ModelBundle {
        ModelBundle::from_bytes(MODEL).expect("the fixture is a model file")
    }

    fn station_term_bundle() -> ModelBundle {
        ModelBundle::from_bytes(STATION_TERM_MODEL).expect("the fixture is a model file")
    }

    fn core_results(predictor: &Predictor, station_term: &[f64], offset: f64) -> Vec<PointResult> {
        let sites: Vec<Site> = LATITUDE
            .iter()
            .zip(&LONGITUDE)
            .zip(&ARV)
            .zip(station_term)
            .map(|(((&latitude, &longitude), &arv), &station_term)| Site {
                latitude,
                longitude,
                arv,
                station_term,
            })
            .collect();
        let options = Options::default().with_offset(offset);
        predictor
            .predict(&HYPOCENTER, &sites, &options)
            .expect("the hypocenter is valid")
    }

    /// Asserts that the columns of the first two sites, which are valid, are
    /// what the core predicts with the station terms, and returns them.
    fn assert_matches_the_core(predictor: &Predictor, station_term: &[f64]) -> Columns {
        let columns = super::predict_columns(
            predictor,
            &HYPOCENTER,
            &LATITUDE,
            &LONGITUDE,
            &ARV,
            station_term,
            0.0,
        )
        .expect("the sites and the hypocenter are valid");
        let expected = core_results(predictor, station_term, 0.0);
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
        columns
    }

    #[test]
    fn predict_columns_matches_the_core() {
        let bundle = bundle();
        let columns = assert_matches_the_core(bundle.predictor(), &STATION_TERM);
        assert_eq!(columns.intensity_class[..2], [4, 4]);
    }

    #[test]
    fn predict_columns_passes_the_station_term() {
        let bundle = station_term_bundle();
        let predictor = bundle.predictor();
        assert_matches_the_core(predictor, &STATION_TERM);
        let with_terms = core_results(predictor, &STATION_TERM, 0.0);
        let without_terms = core_results(predictor, &NO_STATION_TERM, 0.0);
        assert_ne!(
            with_terms[0].regression.to_bits(),
            without_terms[0].regression.to_bits(),
            "the station term of the first site changes its prediction"
        );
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
            &NO_STATION_TERM,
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
    fn predict_columns_marks_a_station_term_that_is_not_finite() {
        let bundle = bundle();
        let columns = super::predict_columns(
            bundle.predictor(),
            &HYPOCENTER,
            &LATITUDE,
            &LONGITUDE,
            &ARV,
            &[f64::NAN, 0.0, 0.0],
            0.0,
        )
        .expect("invalid sites are reported in the status, not as an error");
        assert_eq!(
            columns.status[..2],
            [2, 0],
            "a model that takes the ARV still checks the station term"
        );
        assert_eq!(columns.intensity_class[0], -1);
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
            &NO_STATION_TERM,
            0.0,
        )
        .expect_err("the longitudes are shorter than the other arrays");
        assert!(
            matches!(
                error,
                CallError::DifferentLengths {
                    latitude: 3,
                    longitude: 2,
                    arv: 3,
                    station_term: 3,
                }
            ),
            "expected the lengths 3, 2, 3, and 3, got {error:?}"
        );
        assert_eq!(
            error.to_string(),
            "site arrays differ in length: latitude 3, longitude 2, arv 3, station term 3"
        );
    }

    #[test]
    fn predict_columns_rejects_station_terms_of_another_length() {
        let bundle = bundle();
        let error = super::predict_columns(
            bundle.predictor(),
            &HYPOCENTER,
            &LATITUDE,
            &LONGITUDE,
            &ARV,
            &NO_STATION_TERM[..2],
            0.0,
        )
        .expect_err("the station terms are shorter than the other arrays");
        assert!(
            matches!(
                error,
                CallError::DifferentLengths {
                    latitude: 3,
                    longitude: 3,
                    arv: 3,
                    station_term: 2,
                }
            ),
            "expected the lengths 3, 3, 3, and 2, got {error:?}"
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
            &NO_STATION_TERM,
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
        let columns = super::predict_columns(
            predictor,
            &HYPOCENTER,
            &LATITUDE,
            &LONGITUDE,
            &ARV,
            &NO_STATION_TERM,
            0.2,
        )
        .expect("the sites and the hypocenter are valid");
        let expected = core_results(predictor, &NO_STATION_TERM, 0.2);
        let unshifted = core_results(predictor, &NO_STATION_TERM, 0.0);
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
