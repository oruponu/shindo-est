//! The table of station terms that comes with models that take them.

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// The first line of a table's text.
const HEADER: &str = "number,station_term";

/// Most rows a table may have. There are about 4,900 stations.
pub(crate) const MAX_ROWS: usize = 65_536;

/// Most characters a station number may have.
const MAX_NUMBER_LENGTH: usize = 32;

/// A row of a table.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) number: String,
    pub(crate) term: f64,
}

/// The station term of each station by its number, to give as
/// [`Site::station_term`](crate::Site::station_term).
#[derive(Clone, Debug, PartialEq)]
pub struct StationTerms {
    // In ascending order of the numbers, compared as bytes.
    rows: Vec<Row>,
}

/// An error in the text of a station term table.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[non_exhaustive]
pub enum StationTermsError {
    /// The first line is not `number,station_term`.
    WrongHeader,
    /// The line is not a station number of 1 to 32 ASCII alphanumeric
    /// characters and a finite station term, separated by a comma.
    InvalidLine {
        /// Line number, starting at 1.
        line: usize,
    },
    /// The station number appears again.
    RepeatedNumber {
        /// Line number of the second appearance, starting at 1.
        line: usize,
    },
    /// The table has no rows.
    NoRows,
    /// The table has more than 65,536 rows.
    TooManyRows,
}

impl fmt::Display for StationTermsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongHeader => write!(f, "line 1: expected the header {HEADER}"),
            Self::InvalidLine { line } => write!(
                f,
                "line {line}: expected a station number of 1 to {MAX_NUMBER_LENGTH} ASCII \
                 alphanumeric characters, and a finite station term"
            ),
            Self::RepeatedNumber { line } => {
                write!(f, "line {line}: the station number appears again")
            }
            Self::NoRows => f.write_str("the station term table has no rows"),
            Self::TooManyRows => f.write_str("the station term table has more than 65,536 rows"),
        }
    }
}

impl std::error::Error for StationTermsError {}

impl StationTerms {
    /// Reads a table from CSV text: the header `number,station_term`, then a
    /// row for each station, in any order.
    ///
    /// A station number is 1 to 32 ASCII alphanumeric characters. It is kept as
    /// written, with its leading zeros, and is case-sensitive. A station term
    /// is a finite number. Spaces and quotation marks are not removed, so a row
    /// that has them is malformed.
    ///
    /// Empty lines after the header are skipped, and CRLF line endings are
    /// accepted, but a leading byte order mark is not.
    ///
    /// # Errors
    ///
    /// Returns a [`StationTermsError`] when the first line is not the header, a
    /// row is malformed or repeats an earlier station number, or the table has
    /// no rows or more than 65,536.
    pub fn parse(text: &str) -> Result<Self, StationTermsError> {
        let mut lines = text.lines().enumerate();
        if lines.next().map(|(_, line)| line) != Some(HEADER) {
            return Err(StationTermsError::WrongHeader);
        }
        let mut terms = BTreeMap::new();
        for (index, line) in lines {
            if line.is_empty() {
                continue;
            }
            if terms.len() == MAX_ROWS {
                return Err(StationTermsError::TooManyRows);
            }
            let line_number = index + 1;
            let Some((number, term)) = parse_row(line) else {
                return Err(StationTermsError::InvalidLine { line: line_number });
            };
            if terms.insert(number, term).is_some() {
                return Err(StationTermsError::RepeatedNumber { line: line_number });
            }
        }
        if terms.is_empty() {
            return Err(StationTermsError::NoRows);
        }
        let rows: Vec<Row> = terms
            .into_iter()
            .map(|(number, term)| Row {
                number: number.to_owned(),
                term,
            })
            .collect();
        Ok(Self { rows })
    }

    /// Builds a table from its rows. Returns `None` unless there is a row, the
    /// numbers are valid and ascend, and the terms are finite.
    #[must_use]
    pub(crate) fn from_rows(rows: Vec<Row>) -> Option<Self> {
        let valid = !rows.is_empty()
            && rows.iter().all(|row| is_row(&row.number, row.term))
            && rows.is_sorted_by(|row, next| row.number < next.number);
        valid.then_some(Self { rows })
    }

    /// Returns the station term of the station with exactly this number, or
    /// `None` when the table does not have it.
    #[must_use]
    pub fn get(&self, number: &str) -> Option<f64> {
        let index = self
            .rows
            .binary_search_by(|row| row.number.as_str().cmp(number))
            .ok()?;
        Some(self.rows[index].term)
    }

    /// Returns the number of stations, which is at least 1.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns whether the table has no stations, which is never the case.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Returns the rows, in ascending order of the numbers.
    #[must_use]
    pub(crate) fn rows(&self) -> &[Row] {
        &self.rows
    }
}

impl FromStr for StationTerms {
    type Err = StationTermsError;

    fn from_str(text: &str) -> Result<Self, StationTermsError> {
        Self::parse(text)
    }
}

fn parse_row(line: &str) -> Option<(&str, f64)> {
    let (number, term) = line.split_once(',')?;
    let term: f64 = term.parse().ok()?;
    is_row(number, term).then_some((number, term))
}

/// Returns whether a table may have a row of `number` and `term`.
fn is_row(number: &str, term: f64) -> bool {
    (1..=MAX_NUMBER_LENGTH).contains(&number.len())
        && number.bytes().all(|byte| byte.is_ascii_alphanumeric())
        && term.is_finite()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> StationTerms {
        StationTerms::parse(text).expect("the table should be valid")
    }

    /// Returns a table of `count` rows with the numbers from 0.
    fn table(count: usize) -> String {
        use std::fmt::Write;

        let mut text = String::from("number,station_term\n");
        for index in 0..count {
            writeln!(text, "{index},0.5").expect("writing to a string should not fail");
        }
        text
    }

    /// Asserts that parsing rejects `row` as an invalid line.
    fn assert_invalid(row: &str) {
        assert_eq!(
            StationTerms::parse(&format!("number,station_term\n9990001,0.1\n{row}\n")),
            Err(StationTermsError::InvalidLine { line: 3 }),
            "{row:?}"
        );
    }

    #[test]
    fn finds_every_row_of_an_unsorted_table() {
        let terms = parse(
            "number,station_term\n9990003,-0.25\nABC,1e-3\n9990001,0.5\n0990003,2\n990003,-1.5\n",
        );

        assert_eq!(terms.len(), 5);
        assert!(!terms.is_empty());
        for (number, term) in [
            ("9990003", -0.25),
            ("ABC", 0.001),
            ("9990001", 0.5),
            ("0990003", 2.0),
            ("990003", -1.5),
        ] {
            assert_eq!(terms.get(number), Some(term), "{number}");
        }
    }

    #[test]
    fn keeps_the_sign_of_zero() {
        let term = parse("number,station_term\n9990001,-0.0\n").get("9990001");
        assert_eq!(term.map(f64::to_bits), Some((-0.0_f64).to_bits()));
    }

    #[test]
    fn finds_only_the_exact_number() {
        let terms = parse("number,station_term\n9990001,0.5\nabc,0.1\n");
        for number in [
            "",
            " 9990001",
            "9990001 ",
            "09990001",
            "999000",
            "\u{ff19}\u{ff19}\u{ff19}\u{ff10}\u{ff10}\u{ff10}\u{ff11}",
            "9990001\0x",
            "ABC",
        ] {
            assert_eq!(terms.get(number), None, "{number:?}");
        }
    }

    #[test]
    fn crlf_and_empty_lines_read_the_same() {
        let expected = parse("number,station_term\n9990001,0.5\n9990002,0.1\n");
        for text in [
            "number,station_term\r\n9990001,0.5\r\n9990002,0.1\r\n",
            "number,station_term\n\n9990001,0.5\n\n\n9990002,0.1",
        ] {
            assert_eq!(parse(text), expected, "{text:?}");
        }
    }

    #[test]
    fn rejects_another_header() {
        for text in [
            "",
            "9990001,0.5\n",
            "\nnumber,station_term\n9990001,0.5\n",
            "\u{feff}number,station_term\n9990001,0.5\n",
            "number, station_term\n9990001,0.5\n",
            "station_term,number\n0.5,9990001\n",
            "number,station_term,name\n9990001,0.5,a\n",
        ] {
            assert_eq!(
                StationTerms::parse(text),
                Err(StationTermsError::WrongHeader),
                "{text:?}"
            );
        }
    }

    #[test]
    fn rejects_another_number_of_columns() {
        for row in ["9990002", "9990002,0.1,0.2", "9990002,0.1,"] {
            assert_invalid(row);
        }
    }

    #[test]
    fn rejects_a_term_that_is_not_a_finite_number() {
        for term in ["", "x", " 0.1", "0.1 ", "nan", "inf", "-inf", "1e999"] {
            assert_invalid(&format!("9990002,{term}"));
        }
    }

    #[test]
    fn rejects_an_invalid_number() {
        for number in [
            "",
            " 9990002",
            "9990002 ",
            "999 0002",
            "999-0002",
            "\"9990002\"",
            "\u{ff19}",
        ] {
            assert_invalid(&format!("{number},0.1"));
        }
    }

    #[test]
    fn limits_the_length_of_a_number() {
        let longest = "9".repeat(32);
        let terms = parse(&format!("number,station_term\n{longest},0.1\n"));
        assert_eq!(terms.get(&longest), Some(0.1));

        assert_invalid(&format!("{longest}9,0.1"));
    }

    #[test]
    fn counts_empty_lines_in_line_numbers() {
        assert_eq!(
            StationTerms::parse("number,station_term\r\n\r\n9990001,0.1\r\n\r\nx\r\n"),
            Err(StationTermsError::InvalidLine { line: 5 })
        );
    }

    #[test]
    fn rejects_a_repeated_number() {
        assert_eq!(
            StationTerms::parse(
                "number,station_term\n9990002,0.1\n9990001,0.1\n9990002,0.1\n9990003,0.1\n"
            ),
            Err(StationTermsError::RepeatedNumber { line: 4 })
        );
    }

    #[test]
    fn rejects_a_table_without_rows() {
        for text in ["number,station_term", "number,station_term\n\n"] {
            assert_eq!(
                StationTerms::parse(text),
                Err(StationTermsError::NoRows),
                "{text:?}"
            );
        }
    }

    #[test]
    fn limits_the_number_of_rows() {
        assert_eq!(parse(&table(65_536)).len(), 65_536);
        assert_eq!(
            StationTerms::parse(&table(65_537)),
            Err(StationTermsError::TooManyRows)
        );
    }

    #[test]
    fn stops_at_the_limit_before_reading_the_rest() {
        let text = format!("{}not a row\n", table(65_536));
        assert_eq!(
            StationTerms::parse(&text),
            Err(StationTermsError::TooManyRows)
        );
    }

    #[test]
    fn errors_name_their_line() {
        assert!(
            StationTermsError::WrongHeader
                .to_string()
                .starts_with("line 1: "),
            "{}",
            StationTermsError::WrongHeader
        );
        for error in [
            StationTermsError::InvalidLine { line: 7 },
            StationTermsError::RepeatedNumber { line: 7 },
        ] {
            assert!(error.to_string().starts_with("line 7: "), "{error}");
        }
    }
}
