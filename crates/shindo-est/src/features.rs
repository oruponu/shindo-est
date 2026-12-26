//! Model input features computed from a hypocenter and a site.

use crate::geodesy;
use crate::input::{Hypocenter, Site};
use crate::slab::SlabGeometry;

/// Number of model features.
pub const FEATURE_COUNT: usize = 14;

/// Index of the feature that depends on the [`SiteInput`].
pub(crate) const SITE_INPUT_COLUMN: usize = 10;

/// Smallest hypocentral distance in km taken for `log_hypo`.
const MIN_HYPOCENTRAL_DISTANCE: f64 = 1.0;

/// The value of the site that a model takes as feature 10. The other features
/// are the same for every model.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum SiteInput {
    /// The common logarithm of [`Site::arv`].
    Arv,
    /// [`Site::station_term`] itself.
    StationTerm,
}

impl SiteInput {
    /// Returns the version of how [`compute`] computes the features with this
    /// site input. Any change that alters the values takes a new version.
    #[must_use]
    pub const fn feature_version(self) -> u32 {
        match self {
            Self::Arv => 1,
            Self::StationTerm => 2,
        }
    }

    /// Returns the site input whose [`SiteInput::feature_version`] is
    /// `version`, or `None` when [`compute`] does not compute that version.
    #[must_use]
    pub const fn from_feature_version(version: u32) -> Option<Self> {
        match version {
            1 => Some(Self::Arv),
            2 => Some(Self::StationTerm),
            _ => None,
        }
    }

    /// Returns the names of the features with this site input, in the order
    /// the models were trained with.
    #[must_use]
    pub const fn feature_names(self) -> [&'static str; FEATURE_COUNT] {
        let site_value = match self {
            Self::Arv => "log_arv",
            Self::StationTerm => "station_term",
        };
        [
            "mj",
            "depth",
            "qlat",
            "qlon",
            "slat",
            "slon",
            "log_hypo",
            "epi",
            "az_sin",
            "az_cos",
            site_value,
            "slab_top",
            "updip",
            "path_frac",
        ]
    }
}

/// Returns the features of a hypocenter and a site for a model that takes
/// `site_input`, in the order of [`SiteInput::feature_names`].
///
/// Unknown values (NaN) propagate to the features that depend on them, except
/// that the path fraction is 0 when any latitude, longitude, or depth is NaN.
#[must_use]
pub fn compute(
    hypocenter: &Hypocenter,
    site: &Site,
    slabs: &SlabGeometry,
    site_input: SiteInput,
) -> [f64; FEATURE_COUNT] {
    let distances = geodesy::distances(hypocenter, site.latitude, site.longitude);
    let azimuth = site_azimuth(hypocenter, site);
    // Not f64::max, which would turn a NaN distance into 1.
    let floored_hypocentral = if distances.hypocentral < MIN_HYPOCENTRAL_DISTANCE {
        MIN_HYPOCENTRAL_DISTANCE
    } else {
        distances.hypocentral
    };
    let site_value = match site_input {
        SiteInput::Arv => libm::log10(site.arv),
        SiteInput::StationTerm => site.station_term,
    };
    [
        hypocenter.magnitude,
        hypocenter.depth,
        hypocenter.latitude,
        hypocenter.longitude,
        site.latitude,
        site.longitude,
        libm::log10(floored_hypocentral),
        distances.epicentral,
        libm::sin(azimuth),
        libm::cos(azimuth),
        site_value,
        slabs.pacific_top_depth(site.latitude, site.longitude),
        slabs.updip_depth_difference(hypocenter, site.latitude, site.longitude),
        slabs.pacific_path_fraction(hypocenter, site.latitude, site.longitude),
    ]
}

/// Returns the azimuth in radians from the epicenter to the site, clockwise
/// from north, using geodetic latitudes on a sphere.
fn site_azimuth(hypocenter: &Hypocenter, site: &Site) -> f64 {
    let lat1 = hypocenter.latitude.to_radians();
    let lat2 = site.latitude.to_radians();
    let delta = geodesy::longitude_difference(hypocenter.longitude, site.longitude).to_radians();
    libm::atan2(
        libm::sin(delta) * libm::cos(lat2),
        libm::cos(lat1) * libm::sin(lat2) - libm::sin(lat1) * libm::cos(lat2) * libm::cos(delta),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slab::test_support;

    fn hypocenter(latitude: f64, longitude: f64, depth: f64) -> Hypocenter {
        Hypocenter {
            latitude,
            longitude,
            depth,
            magnitude: 6.0,
        }
    }

    fn site(latitude: f64, longitude: f64) -> Site {
        Site {
            latitude,
            longitude,
            arv: 1.0,
            station_term: 0.0,
        }
    }

    fn features(hypocenter: &Hypocenter, site: &Site) -> [f64; FEATURE_COUNT] {
        features_with(hypocenter, site, SiteInput::Arv)
    }

    fn features_with(
        hypocenter: &Hypocenter,
        site: &Site,
        site_input: SiteInput,
    ) -> [f64; FEATURE_COUNT] {
        super::compute(hypocenter, site, &test_support::geometry(), site_input)
    }

    fn feature(values: &[f64; FEATURE_COUNT], name: &str) -> f64 {
        let index = SiteInput::Arv
            .feature_names()
            .iter()
            .position(|&candidate| candidate == name)
            .expect("the name should be a feature");
        values[index]
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn names_follow_the_trained_order() {
        // Spelled out again so that swapping two names together with their
        // columns fails here, even though the other tests look columns up by name.
        let cases = [
            (SiteInput::Arv, "log_arv"),
            (SiteInput::StationTerm, "station_term"),
        ];
        for (site_input, site_value) in cases {
            assert_eq!(
                site_input.feature_names(),
                [
                    "mj",
                    "depth",
                    "qlat",
                    "qlon",
                    "slat",
                    "slon",
                    "log_hypo",
                    "epi",
                    "az_sin",
                    "az_cos",
                    site_value,
                    "slab_top",
                    "updip",
                    "path_frac",
                ]
            );
        }
    }

    #[test]
    fn each_site_input_has_its_feature_version() {
        assert_eq!(SiteInput::Arv.feature_version(), 1);
        assert_eq!(SiteInput::StationTerm.feature_version(), 2);

        let cases = [
            (0, None),
            (1, Some(SiteInput::Arv)),
            (2, Some(SiteInput::StationTerm)),
            (3, None),
        ];
        for (version, expected) in cases {
            assert_eq!(
                SiteInput::from_feature_version(version),
                expected,
                "{version}"
            );
        }
    }

    #[test]
    fn station_term_replaces_only_the_arv_column() {
        // Every feature has a value here, so that no column passes as NaN.
        let hypocenter = hypocenter(36.5, 140.0, 400.0);
        for station_term in [0.4, -0.4, -0.0] {
            let site = Site {
                arv: 2.0,
                station_term,
                ..site(37.0, 141.0)
            };
            let mut expected = features(&hypocenter, &site);
            assert!(expected.iter().all(|value| !value.is_nan()), "{expected:?}");
            expected[10] = station_term;

            let values = features_with(&hypocenter, &site, SiteInput::StationTerm);

            assert_eq!(
                values.map(f64::to_bits),
                expected.map(f64::to_bits),
                "{values:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn arv_features_ignore_the_station_term() {
        let hypocenter = hypocenter(36.5, 140.0, 400.0);
        let unknown = site(37.0, 141.0);
        let known = Site {
            station_term: 0.4,
            ..unknown
        };

        let expected = features(&hypocenter, &unknown);
        let values = features(&hypocenter, &known);

        assert_eq!(
            values.map(f64::to_bits),
            expected.map(f64::to_bits),
            "{values:?}, expected {expected:?}"
        );
    }

    #[test]
    fn same_point_has_zero_epicentral_and_north_azimuth() {
        let values = features(&hypocenter(35.0, 135.0, 10.0), &site(35.0, 135.0));

        assert_close(feature(&values, "mj"), 6.0, 0.0);
        assert_close(feature(&values, "depth"), 10.0, 0.0);
        assert_close(feature(&values, "log_hypo"), 1.0, 1e-9);
        assert_close(feature(&values, "epi"), 0.0, 1e-9);
        assert_close(feature(&values, "az_sin"), 0.0, 0.0);
        assert_close(feature(&values, "az_cos"), 1.0, 0.0);
        assert_close(feature(&values, "log_arv"), 0.0, 0.0);
    }

    #[test]
    fn coordinates_keep_hypocenter_and_site_apart() {
        let values = features(&hypocenter(35.0, 135.0, 10.0), &site(36.0, 137.0));

        assert_close(feature(&values, "qlat"), 35.0, 0.0);
        assert_close(feature(&values, "qlon"), 135.0, 0.0);
        assert_close(feature(&values, "slat"), 36.0, 0.0);
        assert_close(feature(&values, "slon"), 137.0, 0.0);
    }

    #[test]
    fn log_arv_is_base_10() {
        let site = Site {
            arv: 100.0,
            ..site(35.0, 135.0)
        };
        let values = features(&hypocenter(35.0, 135.0, 10.0), &site);

        assert_close(feature(&values, "log_arv"), 2.0, 1e-12);
    }

    #[test]
    fn zero_depth_at_the_epicenter_has_zero_log_hypo() {
        let values = features(&hypocenter(35.0, 135.0, 0.0), &site(35.0, 135.0));

        assert_close(feature(&values, "log_hypo"), 0.0, 0.0);
    }

    #[test]
    fn distances_come_from_geodesy() {
        let shallow = hypocenter(35.0, 135.0, 0.0);
        let values = features(&shallow, &site(36.0, 137.0));
        let distances = geodesy::distances(&shallow, 36.0, 137.0);

        assert_close(
            feature(&values, "log_hypo"),
            libm::log10(distances.hypocentral),
            1e-12,
        );
        assert_close(feature(&values, "epi"), distances.epicentral, 1e-9);
        let epi = feature(&values, "epi");
        assert!(epi > 100.0, "{epi}");
    }

    #[test]
    fn distances_under_1_km_count_as_1_km() {
        let values = features(&hypocenter(35.0, 135.0, 0.5), &site(35.0, 135.0));

        assert_close(feature(&values, "log_hypo"), 0.0, 0.0);
    }

    #[test]
    fn unknown_depth_gives_nan_log_hypo() {
        // As in the trained data: the floor of 1 km does not hide a NaN distance.
        let values = features(&hypocenter(35.0, 135.0, f64::NAN), &site(36.0, 135.0));
        let log_hypo = feature(&values, "log_hypo");

        assert!(log_hypo.is_nan(), "{log_hypo}");
    }

    #[test]
    fn azimuth_points_north_and_east() {
        let north = features(&hypocenter(35.0, 135.0, 10.0), &site(36.0, 135.0));
        let east = features(&hypocenter(35.0, 135.0, 10.0), &site(35.0, 136.0));

        assert_close(feature(&north, "az_sin"), 0.0, 1e-12);
        assert_close(feature(&north, "az_cos"), 1.0, 1e-12);
        let east_sin = feature(&east, "az_sin");
        assert!(east_sin > 0.99, "{east_sin}");
    }

    #[test]
    fn azimuth_follows_the_great_circle() {
        // A flat atan2(longitude difference, latitude difference) would give
        // due east (1, 0) here.
        let values = features(&hypocenter(60.0, 0.0, 10.0), &site(60.0, 90.0));

        assert_close(feature(&values, "az_sin"), 0.755_928_946_018_454_4, 1e-12);
        assert_close(feature(&values, "az_cos"), 0.654_653_670_707_977_2, 1e-12);
    }

    #[test]
    fn same_point_across_the_date_line_points_north() {
        let values = features(&hypocenter(35.0, 180.0, 10.0), &site(35.0, -180.0));

        assert_close(feature(&values, "az_sin"), 0.0, 0.0);
        assert_close(feature(&values, "az_cos"), 1.0, 0.0);
        assert_close(feature(&values, "epi"), 0.0, 1e-9);
    }

    #[test]
    fn azimuth_crosses_the_date_line() {
        let east = features(&hypocenter(0.0, 179.0, 10.0), &site(0.0, -179.0));
        let west = features(&hypocenter(0.0, -179.0, 10.0), &site(0.0, 179.0));

        assert_close(feature(&east, "az_sin"), 1.0, 1e-12);
        assert_close(feature(&west, "az_sin"), -1.0, 1e-12);
    }

    #[test]
    fn slab_columns_use_the_geometry() {
        let values = features(&hypocenter(36.5, 140.0, 400.0), &site(37.0, 141.0));

        assert_close(feature(&values, "slab_top"), 300.0, 1e-9);
        assert_close(feature(&values, "updip"), 100.0, 1e-9);
    }

    #[test]
    fn slab_columns_take_the_top_under_the_site() {
        // The hypocenter is over the Kuril grid (300 km) and the site over the
        // Izu-Bonin grid (250 km).
        let values = features(&hypocenter(36.5, 140.0, 400.0), &site(34.9, 140.0));

        assert_close(feature(&values, "slab_top"), 250.0, 1e-9);
        assert_close(feature(&values, "updip"), 150.0, 1e-9);
    }

    #[test]
    fn path_fraction_uses_the_geometry() {
        // The vertical path up from 320 km is in the 300 to 350 km slab at 4 of
        // its 60 midpoints.
        let values = features(&hypocenter(36.5, 140.0, 320.0), &site(36.5, 140.0));

        assert_close(feature(&values, "path_frac"), 4.0 / 60.0, 1e-12);
    }

    #[test]
    fn unknown_coordinates_give_zero_path_fraction() {
        // With every value known, the path is in the slab at 4 of its 60
        // midpoints, as in path_fraction_uses_the_geometry.
        let cases = [
            (
                "hypocenter latitude",
                features(&hypocenter(f64::NAN, 140.0, 320.0), &site(36.5, 140.0)),
            ),
            (
                "hypocenter longitude",
                features(&hypocenter(36.5, f64::NAN, 320.0), &site(36.5, 140.0)),
            ),
            (
                "hypocenter depth",
                features(&hypocenter(36.5, 140.0, f64::NAN), &site(36.5, 140.0)),
            ),
            (
                "site latitude",
                features(&hypocenter(36.5, 140.0, 320.0), &site(f64::NAN, 140.0)),
            ),
            (
                "site longitude",
                features(&hypocenter(36.5, 140.0, 320.0), &site(36.5, f64::NAN)),
            ),
        ];
        for (unknown, values) in cases {
            let path_frac = feature(&values, "path_frac");
            assert!(path_frac == 0.0, "unknown {unknown}: {path_frac}");
        }
    }

    #[test]
    fn far_away_site_does_not_panic() {
        let values = features(&hypocenter(36.5, 140.0, 400.0), &site(-35.0, -170.0));
        let slab_top = feature(&values, "slab_top");

        assert!(slab_top.is_nan(), "{slab_top}");
        assert_close(feature(&values, "path_frac"), 0.0, 0.0);
    }
}
