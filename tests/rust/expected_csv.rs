//! Reads the `expected.csv` files of `tests/fixtures/bundle` and
//! `tests/fixtures/station-term-bundle` for the tests of the C ABI and the
//! command line, which include this file with
//! `#[path = "../../../tests/rust/expected_csv.rs"] mod expected_csv;`.
//!
//! The files are written by the core's `model_bundle` test: a header, then one
//! row per site for each call, holding the call's hypocenter and offset, the
//! site, its features, and the prediction. This reader keeps what a binding
//! that does not return features can compare.

/// The text of `expected.csv` in `tests/fixtures/bundle`, included at build
/// time so that tests under Miri, which cannot open files, can read it too.
pub const TEXT: &str = include_str!("../fixtures/bundle/expected.csv");

/// The text of `expected.csv` in `tests/fixtures/station-term-bundle`, whose
/// models take the station term.
pub const STATION_TERM_TEXT: &str = include_str!("../fixtures/station-term-bundle/expected.csv");

/// One call of `expected.csv`: a hypocenter and offset with its sites.
pub struct Call {
    pub latitude: f64,
    pub longitude: f64,
    pub depth: f64,
    pub magnitude: f64,
    pub offset: f64,
    pub rows: Vec<Row>,
}

pub struct Row {
    pub site_latitude: f64,
    pub site_longitude: f64,
    pub site_arv: f64,
    /// The station term, or 0 in a file without the column, whose models do
    /// not take it.
    pub site_station_term: f64,
    /// The status as the C ABI gives it: 0 ok, 1 out of scope, 2 invalid
    /// input.
    pub status: i32,
    /// The intensity class from 0 to 9, or -1 without an instrumental
    /// intensity.
    pub intensity_class: i32,
    pub instrumental: f64,
    pub probability: f64,
    pub regression: f64,
}

struct Fields<'text> {
    header: &'text [&'text str],
    values: Vec<&'text str>,
    line_number: usize,
}

impl Fields<'_> {
    fn text(&self, column: &str) -> &str {
        let index = self
            .header
            .iter()
            .position(|name| *name == column)
            .unwrap_or_else(|| panic!("line 1 of expected.csv has no column {column}"));
        let count = self.header.iter().filter(|name| **name == column).count();
        assert!(
            count == 1,
            "line 1 of expected.csv has {count} columns named {column}"
        );
        self.values
            .get(index)
            .unwrap_or_else(|| panic!("line {} of expected.csv has no {column}", self.line_number))
    }

    fn number(&self, column: &str) -> f64 {
        let text = self.text(column);
        text.parse().unwrap_or_else(|error| {
            panic!(
                "line {}, {column}: {text:?} is not a number: {error}",
                self.line_number
            )
        })
    }

    /// Returns the number in `column`, or `default` when the header lacks it.
    fn number_or(&self, column: &str, default: f64) -> f64 {
        if self.header.contains(&column) {
            self.number(column)
        } else {
            default
        }
    }

    fn integer(&self, column: &str) -> i32 {
        let text = self.text(column);
        text.parse().unwrap_or_else(|error| {
            panic!(
                "line {}, {column}: {text:?} is not an integer: {error}",
                self.line_number
            )
        })
    }
}

/// Reads the calls of `text`, in order. Consecutive rows whose hypocenter
/// and offset have the same bits belong to one call. While reading a row,
/// panics, naming the line and the column, when a column it reads is repeated
/// in the header, has a value that cannot be read, or, other than
/// `site_station_term`, is missing. A file without rows gives no calls.
#[must_use]
pub fn parse(text: &str) -> Vec<Call> {
    // lines() also removes the CR of a CRLF line ending.
    let mut lines = text.lines();
    let header: Vec<&str> = lines
        .next()
        .expect("expected.csv has a header")
        .split(',')
        .collect();
    let mut calls: Vec<Call> = Vec::new();
    for (index, line) in lines.enumerate() {
        if line.is_empty() {
            continue;
        }
        let fields = Fields {
            header: &header,
            values: line.split(',').collect(),
            line_number: index + 2,
        };
        let call = Call {
            latitude: fields.number("hypocenter_latitude"),
            longitude: fields.number("hypocenter_longitude"),
            depth: fields.number("hypocenter_depth"),
            magnitude: fields.number("hypocenter_magnitude"),
            offset: fields.number("offset"),
            rows: Vec::new(),
        };
        let row = Row {
            site_latitude: fields.number("site_latitude"),
            site_longitude: fields.number("site_longitude"),
            site_arv: fields.number("site_arv"),
            site_station_term: fields.number_or("site_station_term", 0.0),
            status: fields.integer("status"),
            intensity_class: fields.integer("intensity_class"),
            instrumental: fields.number("instrumental"),
            probability: fields.number("probability"),
            regression: fields.number("regression"),
        };
        match calls.last_mut() {
            Some(last) if same_call(last, &call) => last.rows.push(row),
            _ => {
                calls.push(Call {
                    rows: vec![row],
                    ..call
                });
            }
        }
    }
    calls
}

/// Returns the rows of a call rotated left by `by`. Every call of
/// `expected.csv` has the same sites in the same order, so a test that sends
/// each call's sites rotated by its index notices a binding that reuses the
/// sites of an earlier call.
#[must_use]
pub fn rotated(rows: &[Row], by: usize) -> Vec<&Row> {
    let mut order: Vec<&Row> = rows.iter().collect();
    let length = order.len();
    if length > 0 {
        order.rotate_left(by % length);
    }
    order
}

/// Returns whether `left` and `right` have the same bits, or are both NaN.
#[must_use]
pub fn same_bits(left: f64, right: f64) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

fn same_call(left: &Call, right: &Call) -> bool {
    let left_inputs = [
        left.latitude,
        left.longitude,
        left.depth,
        left.magnitude,
        left.offset,
    ];
    let right_inputs = [
        right.latitude,
        right.longitude,
        right.depth,
        right.magnitude,
        right.offset,
    ];
    left_inputs
        .iter()
        .zip(&right_inputs)
        .all(|(left_value, right_value)| left_value.to_bits() == right_value.to_bits())
}
