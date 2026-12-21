//! Calls `shindo_est_predict` with every call in `expected.csv` and compares
//! the results with the file, bit for bit.

use std::mem;
use std::ptr::{self, NonNull};

use shindo_est_ffi::{
    SHINDO_EST_OK, shindo_est_hypocenter, shindo_est_model, shindo_est_model_close,
    shindo_est_model_open, shindo_est_options, shindo_est_predict, shindo_est_result,
    shindo_est_site,
};

#[path = "../../../tests/rust/expected_csv.rs"]
#[expect(dead_code, reason = "the C ABI does not take station terms")]
mod expected_csv;

use expected_csv::{Call, Row};

/// The synthetic model file that `expected.csv` was written from.
const MODEL: &[u8] = include_bytes!("../../../tests/fixtures/bundle/model.bin");

/// The number of calls written to `expected.csv`.
const CALL_COUNT: usize = 5;

/// The number of sites in each call of `expected.csv`.
const SITES_PER_CALL: usize = 6;

/// The `intensity_class` of a site without an instrumental intensity.
const NO_INTENSITY_CLASS: i32 = -1;

/// A result with values no prediction writes, so that a field the library
/// leaves unwritten fails the comparison.
const UNWRITTEN: shindo_est_result = shindo_est_result {
    status: 77,
    intensity_class: 77,
    instrumental: 77.0,
    probability: 77.0,
    regression: 77.0,
};

struct Model(NonNull<shindo_est_model>);

impl Model {
    fn open() -> Self {
        let mut model = ptr::null_mut();
        // SAFETY: `MODEL` is valid for its length, and `model` for writing.
        let code = unsafe { shindo_est_model_open(MODEL.as_ptr(), MODEL.len(), &raw mut model) };
        assert_eq!(code, SHINDO_EST_OK);
        Self(NonNull::new(model).expect("a successful open writes the handle"))
    }

    /// Predicts the sites of `rows` with the hypocenter and offset of `call`.
    fn predict(&self, call: &Call, rows: &[&Row]) -> Vec<shindo_est_result> {
        let hypocenter = shindo_est_hypocenter {
            latitude: call.latitude,
            longitude: call.longitude,
            depth: call.depth,
            magnitude: call.magnitude,
        };
        let mut sites = Vec::new();
        for row in rows {
            sites.push(shindo_est_site {
                latitude: row.site_latitude,
                longitude: row.site_longitude,
                arv: row.site_arv,
            });
        }
        let options = shindo_est_options {
            size: mem::size_of::<shindo_est_options>() as u64,
            offset: call.offset,
            max_threads: 0,
            reserved: 0,
        };
        let mut out = vec![UNWRITTEN; sites.len()];
        // SAFETY: the handle is open, `hypocenter`, `sites`, and `options`
        // are valid for reading, and `out` holds a result for each site.
        let code = unsafe {
            shindo_est_predict(
                self.0.as_ptr(),
                &raw const hypocenter,
                sites.as_ptr(),
                sites.len(),
                &raw const options,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(code, SHINDO_EST_OK);
        out
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: the handle is open and no borrow of it is left.
        unsafe { shindo_est_model_close(self.0.as_ptr()) };
    }
}

/// Asserts that two parsed files hold the same calls and rows, bit for bit.
fn assert_same_calls(left: &[Call], right: &[Call]) {
    assert_eq!(left.len(), right.len());
    let call_pairs = left.iter().zip(right);
    for (call_index, (left_call, right_call)) in call_pairs.enumerate() {
        let left_inputs = [
            left_call.latitude,
            left_call.longitude,
            left_call.depth,
            left_call.magnitude,
            left_call.offset,
        ];
        let right_inputs = [
            right_call.latitude,
            right_call.longitude,
            right_call.depth,
            right_call.magnitude,
            right_call.offset,
        ];
        assert_same_values(&left_inputs, &right_inputs, &format!("call {call_index}"));
        assert_eq!(
            left_call.rows.len(),
            right_call.rows.len(),
            "call {call_index}"
        );
        let row_pairs = left_call.rows.iter().zip(&right_call.rows);
        for (row_index, (left_row, right_row)) in row_pairs.enumerate() {
            let context = format!("call {call_index}, row {row_index}");
            assert_eq!(left_row.status, right_row.status, "{context}");
            assert_eq!(
                left_row.intensity_class, right_row.intensity_class,
                "{context}"
            );
            assert_same_values(&row_values(left_row), &row_values(right_row), &context);
        }
    }
}

/// Returns the numbers of `row` in the order of the file.
fn row_values(row: &Row) -> [f64; 6] {
    [
        row.site_latitude,
        row.site_longitude,
        row.site_arv,
        row.instrumental,
        row.probability,
        row.regression,
    ]
}

fn assert_same_values(left: &[f64], right: &[f64], context: &str) {
    let pairs = left.iter().zip(right);
    for (index, (&left_value, &right_value)) in pairs.enumerate() {
        assert!(
            expected_csv::same_bits(left_value, right_value),
            "{context}, value {index}: {left_value} and {right_value}"
        );
    }
}

#[test]
fn reads_every_call_of_expected_csv() {
    let calls = expected_csv::parse(expected_csv::TEXT);

    assert_eq!(calls.len(), CALL_COUNT);
    for (index, call) in calls.iter().enumerate() {
        assert_eq!(call.rows.len(), SITES_PER_CALL, "call {index}");
    }
}

#[test]
fn reader_accepts_crlf() {
    // Normalized to LF first, so that the test does not depend on how the
    // file was checked out.
    let lf = expected_csv::TEXT.replace("\r\n", "\n");
    let crlf = lf.replace('\n', "\r\n");

    assert_same_calls(&expected_csv::parse(&crlf), &expected_csv::parse(&lf));
}

#[test]
#[should_panic(expected = "line 1 of expected.csv has 2 columns named probability")]
fn reader_rejects_a_repeated_column() {
    let lf = expected_csv::TEXT.replace("\r\n", "\n");
    let (header, rest) = lf.split_once('\n').expect("expected.csv has a header");
    let text = format!("{header},probability\n{rest}");

    let _ = expected_csv::parse(&text);
}

#[test]
fn rotated_moves_rows_left() {
    let calls = expected_csv::parse(expected_csv::TEXT);
    let rows = &calls[0].rows;

    for by in [0, 1, SITES_PER_CALL + 2] {
        let order = expected_csv::rotated(rows, by);
        assert_eq!(order.len(), rows.len(), "by {by}");
        for (index, row) in order.into_iter().enumerate() {
            let source = &rows[(index + by) % rows.len()];
            assert!(ptr::eq(row, source), "by {by}, row {index}");
        }
    }
}

#[test]
fn same_bits_tells_values_apart() {
    assert!(expected_csv::same_bits(4.1, 4.1), "a value matches itself");
    assert!(
        !expected_csv::same_bits(4.1, 4.1_f64.next_up()),
        "values one ulp apart differ: {}",
        4.1_f64.next_up()
    );
    assert!(
        !expected_csv::same_bits(0.0, -0.0),
        "0.0 and -0.0 differ in the sign bit"
    );
    assert!(
        !expected_csv::same_bits(f64::NAN, 0.0),
        "NaN does not match a number"
    );
    assert!(
        expected_csv::same_bits(f64::NAN, -f64::NAN),
        "NaN values with different bits count as equal"
    );
}

#[test]
fn predictions_match_expected_csv() {
    let model = Model::open();

    let calls = expected_csv::parse(expected_csv::TEXT);
    for (call_index, call) in calls.iter().enumerate() {
        let rows = expected_csv::rotated(&call.rows, call_index);
        let results = model.predict(call, &rows);
        assert_eq!(results.len(), rows.len(), "call {call_index}");
        let pairs = results.iter().zip(rows);
        for (row_index, (result, row)) in pairs.enumerate() {
            let context = format!("call {call_index}, row {row_index}");
            assert_eq!(result.status, row.status, "{context}");
            assert_eq!(result.intensity_class, row.intensity_class, "{context}");
            let computed = [result.instrumental, result.probability, result.regression];
            let expected = [row.instrumental, row.probability, row.regression];
            assert_same_values(&computed, &expected, &context);
        }
    }
}

#[test]
fn expected_csv_has_rows_without_values() {
    let model = Model::open();
    let mut rows_without_values = 0;

    for call in &expected_csv::parse(expected_csv::TEXT) {
        let rows = expected_csv::rotated(&call.rows, 0);
        let results = model.predict(call, &rows);
        let pairs = results.iter().zip(rows);
        for (result, row) in pairs {
            if row.instrumental.is_nan() {
                rows_without_values += 1;
                assert_eq!(row.intensity_class, NO_INTENSITY_CLASS);
                assert!(result.instrumental.is_nan(), "{}", result.instrumental);
                assert_eq!(result.intensity_class, NO_INTENSITY_CLASS);
            }
        }
    }

    assert!(rows_without_values > 0, "{rows_without_values}");
}
