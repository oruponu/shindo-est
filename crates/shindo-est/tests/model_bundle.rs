//! Checks the model files in `tests/fixtures` against the text sources they
//! were packed from, so that a change to the layout of model files shows, and
//! checks the library's features and predictions against their `expected.csv`.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use shindo_est::features;
use shindo_est::{
    HurdleParams, Hypocenter, IntensityClass, Manifest, Model, ModelBundle, Options, PointResult,
    PointStatus, Predictor, Site, SiteInput, SlabGeometry, SlabGrid, StationTerms, lightgbm_text,
};

/// A hypocenter under the Kuril grid, closer than 100 km to every site but
/// the one outside the grids, with a magnitude above the regressor's split.
const HYPOCENTER: Hypocenter = Hypocenter {
    latitude: 35.02,
    longitude: 140.02,
    depth: 80.0,
    magnitude: 6.5,
};

/// [`HYPOCENTER`] with a magnitude below the regressor's split.
const SMALLER: Hypocenter = Hypocenter {
    magnitude: 5.5,
    ..HYPOCENTER
};

/// A hypocenter under the Izu-Bonin grid that differs from [`HYPOCENTER`] in
/// every field, so that a binding that gives one row the hypocenter of
/// another fails on `expected.csv`.
const ELSEWHERE: Hypocenter = Hypocenter {
    latitude: 34.9,
    longitude: 140.1,
    depth: 50.0,
    magnitude: 6.8,
};

/// [`HYPOCENTER`] with an unknown depth, which puts the call out of scope.
const UNKNOWN_DEPTH: Hypocenter = Hypocenter {
    depth: f64::NAN,
    ..HYPOCENTER
};

/// One call written to `expected.csv`.
struct ExpectedCall {
    hypocenter: Hypocenter,
    offset: f64,
}

/// The calls written to `expected.csv`, in order.
const EXPECTED_CALLS: [ExpectedCall; 5] = [
    ExpectedCall {
        hypocenter: HYPOCENTER,
        offset: 0.0,
    },
    ExpectedCall {
        hypocenter: SMALLER,
        offset: 0.0,
    },
    ExpectedCall {
        hypocenter: HYPOCENTER,
        offset: 0.2,
    },
    ExpectedCall {
        hypocenter: UNKNOWN_DEPTH,
        offset: 0.0,
    },
    ExpectedCall {
        hypocenter: ELSEWHERE,
        offset: 0.0,
    },
];

/// The `intensity_class` of a row without an instrumental intensity, as the
/// C ABI gives it.
const NO_INTENSITY_CLASS: i32 = -1;

/// The sites of [`ARV`].
const SITES: [Site; 6] = [
    // Over the Kuril slab at 54 km, shallower than the classifier's split at 60 km.
    Site {
        latitude: 35.02,
        longitude: 140.02,
        arv: 1.0,
        station_term: 0.0,
    },
    // Over the Kuril slab at 84 km, deeper than the split, with an ARV above 1.
    Site {
        latitude: 35.02,
        longitude: 140.17,
        arv: 2.0,
        station_term: 0.0,
    },
    // In a cell that touches the Kuril node without a point.
    Site {
        latitude: 35.12,
        longitude: 140.12,
        arv: 1.0,
        station_term: 0.0,
    },
    // Over the Izu-Bonin slab at 30 km.
    Site {
        latitude: 34.9,
        longitude: 140.1,
        arv: 1.0,
        station_term: 0.0,
    },
    // Outside both grids, farther than 100 km from the hypocenter.
    Site {
        latitude: 40.0,
        longitude: 135.0,
        arv: 1.0,
        station_term: 0.0,
    },
    // An invalid ARV.
    Site {
        latitude: 35.02,
        longitude: 140.02,
        arv: 0.0,
        station_term: 0.0,
    },
];

/// The sites of [`STATION_TERM`], at the places of [`SITES`]. Both of its
/// models split the station terms at 0.125 and at -0.125.
const STATION_TERM_SITES: [Site; 7] = [
    // The station term of a site where it is unknown.
    Site {
        arv: 1.0,
        station_term: 0.0,
        ..SITES[0]
    },
    // Above both splits.
    Site {
        arv: 2.0,
        station_term: 0.4,
        ..SITES[1]
    },
    // Below both splits.
    Site {
        arv: 1.0,
        station_term: -0.3,
        ..SITES[2]
    },
    // Another ARV, which the models do not take, and a zero with a sign.
    Site {
        arv: 0.5,
        station_term: -0.0,
        ..SITES[3]
    },
    // At the split at 0.125, which goes left.
    Site {
        arv: 1.0,
        station_term: 0.125,
        ..SITES[4]
    },
    // An invalid ARV, which counts even though the models do not take it.
    Site {
        arv: 0.0,
        station_term: 0.4,
        ..SITES[0]
    },
    // An invalid station term.
    Site {
        arv: 1.0,
        station_term: f64::NAN,
        ..SITES[0]
    },
];

/// The raw scores of a fixture's two models at one site.
struct RawScores {
    classifier: f64,
    regressor: f64,
}

/// The raw scores at each valid site of [`SITES`] for [`HYPOCENTER`], written
/// as the sum of the leaves each site reaches, tree by tree. Between them, the
/// sites take both branches of every split but the one on `mj`, whose other
/// branch [`SMALLER`] takes.
const RAW_SCORES: [RawScores; 5] = [
    // log_hypo under 2, slab_top 54; mj above 6, log_arv 0, path_frac 19/60.
    RawScores {
        classifier: 2.0 + 0.3,
        regressor: 4.0 - 0.3 + 0.2,
    },
    // log_hypo under 2, slab_top 84; log_arv above 0, path_frac 12/60.
    RawScores {
        classifier: 2.0 - 0.2,
        regressor: 4.0 + 0.3 + 0.1,
    },
    // log_hypo under 2, slab_top NaN (left); log_arv 0, path_frac 16/60.
    RawScores {
        classifier: 2.0 + 0.3,
        regressor: 4.0 - 0.3 + 0.2,
    },
    // log_hypo under 2, slab_top 30; log_arv 0, path_frac 13/60.
    RawScores {
        classifier: 2.0 + 0.3,
        regressor: 4.0 - 0.3 + 0.1,
    },
    // log_hypo above 2, slab_top NaN (left); log_arv 0, path_frac 0.
    RawScores {
        classifier: -1.0 + 0.3,
        regressor: 4.0 - 0.3 + 0.1,
    },
];

/// The raw scores at each valid site of [`STATION_TERM_SITES`] for
/// [`HYPOCENTER`], written as [`RAW_SCORES`] is. The leaves of the split at
/// 0.125 come third in the classifier and second in the regressor. Those of the
/// split at -0.125 come last in both, and add nothing above it.
const STATION_TERM_RAW_SCORES: [RawScores; 5] = [
    // log_hypo under 2, slab_top 54, station_term 0; mj above 6, path_frac
    // 19/60.
    RawScores {
        classifier: 2.0 + 0.3 - 0.1,
        regressor: 4.0 - 0.3 + 0.2,
    },
    // log_hypo under 2, slab_top 84, station_term above 0.125; path_frac 12/60.
    RawScores {
        classifier: 2.0 - 0.2 + 0.6,
        regressor: 4.0 + 0.3 + 0.1,
    },
    // log_hypo under 2, slab_top NaN (left), station_term below -0.125;
    // path_frac 16/60.
    RawScores {
        classifier: 2.0 + 0.3 - 0.1 - 0.4,
        regressor: 4.0 - 0.3 + 0.2 - 0.5,
    },
    // log_hypo under 2, slab_top 30, station_term -0; path_frac 13/60.
    RawScores {
        classifier: 2.0 + 0.3 - 0.1,
        regressor: 4.0 - 0.3 + 0.1,
    },
    // log_hypo above 2, slab_top NaN (left), station_term 0.125 (left);
    // path_frac 0.
    RawScores {
        classifier: -1.0 + 0.3 - 0.1,
        regressor: 4.0 - 0.3 + 0.1,
    },
];

/// How much lower the regressor's leaf for [`SMALLER`] is than for
/// [`HYPOCENTER`], in both fixtures.
const SMALLER_REGRESSOR_DROP: f64 = 2.0;

/// Largest difference accepted between a score worked out here and the
/// library's, which may round differently.
const TOLERANCE: f64 = 1e-12;

/// A model file fixture: a folder in `tests/fixtures`, and what the tests
/// expect of its models.
struct Fixture {
    folder: &'static str,
    site_input: SiteInput,
    /// The sites of every call, with the invalid ones last.
    sites: &'static [Site],
    /// The raw scores at each valid site of `sites` for [`HYPOCENTER`].
    raw_scores: &'static [RawScores],
}

/// The fixture whose models take the ARV.
const ARV: Fixture = Fixture {
    folder: "bundle",
    site_input: SiteInput::Arv,
    sites: &SITES,
    raw_scores: &RAW_SCORES,
};

/// The fixture whose models take the station term.
const STATION_TERM: Fixture = Fixture {
    folder: "station-term-bundle",
    site_input: SiteInput::StationTerm,
    sites: &STATION_TERM_SITES,
    raw_scores: &STATION_TERM_RAW_SCORES,
};

const FIXTURES: [Fixture; 2] = [ARV, STATION_TERM];

/// The parts of a model file, read from a fixture's text sources.
struct Sources {
    manifest: Manifest,
    classifier: Model,
    regressor: Model,
    slabs: SlabGeometry,
    station_terms: Option<StationTerms>,
}

impl Fixture {
    fn path(&self, file: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures")
            .join(self.folder)
            .join(file)
    }

    fn read(&self, file: &str) -> String {
        let path = self.path(file);
        fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    fn committed_file(&self) -> Vec<u8> {
        let path = self.path("model.bin");
        fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    fn committed_bundle(&self) -> ModelBundle {
        ModelBundle::from_bytes(&self.committed_file())
            .unwrap_or_else(|error| panic!("{}/model.bin: {error}", self.folder))
    }

    fn sources(&self) -> Sources {
        // Both fixtures share these grids.
        let grid = |file| SlabGrid::parse(&ARV.read(file)).expect("the grid should be valid");
        Sources {
            manifest: Manifest::parse(&self.read("manifest.txt"))
                .expect("the manifest should be valid"),
            classifier: lightgbm_text::parse(&self.read("classifier.txt"))
                .expect("the classifier should be valid"),
            regressor: lightgbm_text::parse(&self.read("regressor.txt"))
                .expect("the regressor should be valid"),
            slabs: SlabGeometry::new(grid("kuril.csv"), grid("izu_bonin.csv")),
            station_terms: self.takes_station_term().then(|| {
                StationTerms::parse(&self.read("station_terms.csv"))
                    .expect("the station terms should be valid")
            }),
        }
    }

    fn takes_station_term(&self) -> bool {
        self.site_input == SiteInput::StationTerm
    }

    /// Returns the predictor made from the sources, without a model file.
    fn source_predictor(&self) -> Predictor {
        let sources = self.sources();
        let hurdle = sources.manifest.hurdle();
        Predictor::new(sources.classifier, sources.regressor, sources.slabs, hurdle)
            .expect("the sources should make a predictor")
    }

    fn predict(&self, predictor: &Predictor, hypocenter: &Hypocenter) -> Vec<PointResult> {
        predictor
            .predict(hypocenter, self.sites, &Options::default())
            .expect("the call should be valid")
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn assert_close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() < TOLERANCE,
        "{context}: {actual} against {expected}"
    );
}

/// Returns the text of the `expected.csv` of `fixture`: a header, then a row
/// for each of its sites in each call of [`EXPECTED_CALLS`], holding the
/// inputs, the features, and the prediction from `model.bin`. Numbers are
/// written as `{:?}` writes them, which reads back as the same bits.
fn expected_values(fixture: &Fixture) -> String {
    let slabs = fixture.sources().slabs;
    let bundle = fixture.committed_bundle();
    let mut columns: Vec<String> = [
        "hypocenter_latitude",
        "hypocenter_longitude",
        "hypocenter_depth",
        "hypocenter_magnitude",
        "offset",
        "site_latitude",
        "site_longitude",
        "site_arv",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    if fixture.takes_station_term() {
        columns.push("site_station_term".to_owned());
    }
    let feature_names = fixture.site_input.feature_names();
    columns.extend(feature_names.map(|name| format!("feature_{name}")));
    columns.extend(
        [
            "status",
            "intensity_class",
            "instrumental",
            "probability",
            "regression",
        ]
        .map(String::from),
    );
    let mut text = columns.join(",");
    text.push('\n');
    let number = |value: &f64| format!("{value:?}");
    for call in &EXPECTED_CALLS {
        let hypocenter = &call.hypocenter;
        let options = Options::default().with_offset(call.offset);
        let results = bundle
            .predictor()
            .predict(hypocenter, fixture.sites, &options)
            .expect("the call should be valid");
        assert_eq!(
            results.len(),
            fixture.sites.len(),
            "the zip below would drop results past the last site; {hypocenter:?}"
        );
        let pairs = fixture.sites.iter().zip(&results);
        for (site, result) in pairs {
            let mut inputs = vec![
                hypocenter.latitude,
                hypocenter.longitude,
                hypocenter.depth,
                hypocenter.magnitude,
                call.offset,
                site.latitude,
                site.longitude,
                site.arv,
            ];
            if fixture.takes_station_term() {
                inputs.push(site.station_term);
            }
            let mut fields: Vec<String> = inputs.iter().map(number).collect();
            let feature_values = features::compute(hypocenter, site, &slabs, fixture.site_input);
            fields.extend(feature_values.iter().map(number));
            let class = IntensityClass::from_instrumental(result.instrumental)
                .map_or(NO_INTENSITY_CLASS, |class| class as i32);
            fields.push((result.status as i32).to_string());
            fields.push(class.to_string());
            let values = [result.instrumental, result.probability, result.regression];
            fields.extend(values.iter().map(number));
            text.push_str(&fields.join(","));
            text.push('\n');
        }
    }
    text
}

/// Asserts that the `expected.csv` of `fixture` is `computed`, naming the first
/// line that differs.
fn assert_expected_csv(fixture: &Fixture, computed: &str) {
    let committed = fixture.read("expected.csv");
    let folder = fixture.folder;
    let mut committed_lines = committed.split('\n');
    let mut computed_lines = computed.split('\n');
    for line_number in 1.. {
        match (committed_lines.next(), computed_lines.next()) {
            (None, None) => break,
            (committed_line, computed_line) if committed_line == computed_line => {}
            (committed_line, computed_line) => panic!(
                "line {line_number} differs: {folder}/expected.csv has {committed_line:?}, the \
                 library gives {computed_line:?}; see tests/fixtures/{folder}/README.md"
            ),
        }
    }
}

#[test]
fn packing_the_fixture_sources_gives_the_committed_file() {
    for fixture in &FIXTURES {
        let sources = fixture.sources();
        let bundle = ModelBundle::new(
            sources.manifest,
            sources.classifier,
            sources.regressor,
            sources.slabs,
            sources.station_terms,
        )
        .expect("the sources should make a model file");
        let folder = fixture.folder;
        assert!(
            bundle.to_bytes() == fixture.committed_file(),
            "the packed bytes differ from {folder}/model.bin; see \
             tests/fixtures/{folder}/README.md"
        );
    }
}

#[test]
fn fixture_sites_take_every_branch() {
    for fixture in &FIXTURES {
        let predictor = fixture.source_predictor();
        let results = fixture.predict(&predictor, &HYPOCENTER);
        let smaller = fixture.predict(&predictor, &SMALLER);
        for (index, scores) in fixture.raw_scores.iter().enumerate() {
            let result = &results[index];
            let site = format!("{}, site {index}", fixture.folder);
            assert_eq!(result.status, PointStatus::Ok, "{site}");
            assert_close(result.probability, sigmoid(scores.classifier), &site);
            assert_close(result.regression, scores.regressor, &site);
            assert_close(
                smaller[index].regression,
                scores.regressor - SMALLER_REGRESSOR_DROP,
                &format!("{site}, smaller"),
            );
        }
        let invalid = &results[fixture.raw_scores.len()..];
        assert!(
            !invalid.is_empty(),
            "{} has no invalid site, so the loop below would check nothing",
            fixture.folder
        );
        for (index, result) in invalid.iter().enumerate() {
            assert_eq!(
                result.status,
                PointStatus::InvalidInput,
                "{}, invalid site {index}",
                fixture.folder
            );
        }
    }
}

#[test]
fn committed_file_predicts_like_the_sources() {
    let bits = |result: &PointResult| {
        [result.instrumental, result.probability, result.regression].map(f64::to_bits)
    };
    for fixture in &FIXTURES {
        let bundle = fixture.committed_bundle();
        let predictor = fixture.source_predictor();
        for hypocenter in [HYPOCENTER, SMALLER] {
            let expected = fixture.predict(&predictor, &hypocenter);
            let actual = fixture.predict(bundle.predictor(), &hypocenter);
            let magnitude = hypocenter.magnitude;
            assert_eq!(
                actual.len(),
                expected.len(),
                "{}, Mj {magnitude}",
                fixture.folder
            );
            let pairs = actual.iter().zip(&expected);
            for (index, (actual, expected)) in pairs.enumerate() {
                let context = format!("{}, Mj {magnitude}, site {index}", fixture.folder);
                assert_eq!(actual.status, expected.status, "{context}");
                assert_eq!(bits(actual), bits(expected), "{context}");
            }
        }
    }
}

#[test]
fn committed_file_carries_its_manifest() {
    let cases = [
        (ARV, "synthetic-fixture", 1),
        (STATION_TERM, "synthetic-station-term-fixture", 2),
    ];
    for (fixture, model_id, feature_version) in cases {
        let bundle = fixture.committed_bundle();
        let manifest = bundle.manifest();
        assert_eq!(manifest.model_id(), model_id);
        assert_eq!(manifest.feature_version(), feature_version, "{model_id}");
        assert_eq!(
            manifest.hurdle(),
            HurdleParams {
                felt_probability: 0.35,
                felt_floor: 0.5,
                unfelt_ceiling: 0.49,
                logit_per_intensity: 1.5,
            },
            "{model_id}"
        );
    }
}

#[test]
fn only_the_station_term_file_carries_a_table() {
    let bundle = STATION_TERM.committed_bundle();
    let terms = bundle.station_terms().expect("the file has station terms");

    assert_eq!(terms.len(), 4);
    for (number, term) in [
        ("0990003", 0.125),
        ("99900", -0.0),
        ("9990001", 0.4),
        ("9990002", -0.3_f64),
    ] {
        let found = terms.get(number).map(f64::to_bits);
        assert_eq!(found, Some(term.to_bits()), "{number}");
    }
    assert_eq!(ARV.committed_bundle().station_terms(), None);
}

#[test]
fn committed_expected_values_match() {
    let write = env::var_os("SHINDO_EST_WRITE_EXPECTED").is_some_and(|value| value == "1");
    for fixture in &FIXTURES {
        let computed = expected_values(fixture);
        if write {
            let path = fixture.path("expected.csv");
            fs::write(&path, &computed)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        }
        assert_expected_csv(fixture, &computed);
    }
}

#[test]
fn expected_values_cover_every_status() {
    for (fixture, column_count, row_count) in [(ARV, 27, 30), (STATION_TERM, 28, 35)] {
        let folder = fixture.folder;
        let text = expected_values(&fixture);
        let lines: Vec<Vec<&str>> = text.lines().map(|line| line.split(',').collect()).collect();
        let (header, rows) = lines.split_first().expect("there is a header");
        assert_eq!(header.len(), column_count, "{folder}");
        assert_eq!(rows.len(), row_count, "{folder}");
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), column_count, "{folder}, row {index}");
        }
        let column = |name| {
            header
                .iter()
                .position(|column| *column == name)
                .unwrap_or_else(|| panic!("{folder} has no column {name}"))
        };
        let status = column("status");
        for code in ["0", "1", "2"] {
            assert!(
                rows.iter().any(|row| row[status] == code),
                "no row of {folder} has status {code}"
            );
        }
        let class = column("intensity_class");
        let no_class = NO_INTENSITY_CLASS.to_string();
        assert!(
            rows.iter().any(|row| row[class] == no_class),
            "no row of {folder} is without an intensity class"
        );
        let hypocenters: BTreeSet<&[&str]> = rows.iter().map(|row| &row[..4]).collect();
        assert!(hypocenters.len() >= 4, "{folder}: {hypocenters:?}");
        let positions: BTreeSet<&[&str]> = rows.iter().map(|row| &row[..2]).collect();
        assert!(positions.len() >= 2, "{folder}: {positions:?}");
    }
}
