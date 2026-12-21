//! The part of a model file that holds the station terms: each station's
//! number and term, in ascending order of the numbers.

use std::str;

use crate::bundle::FormatError;
use crate::bundle::codec::{self, Reader, Writer};
use crate::station_terms::{self, Row, StationTerms};

/// Writes the rows of a table.
///
/// # Panics
///
/// Panics if the number of rows does not fit in `u32`, or the length of a
/// station number in `u8`.
pub(crate) fn write(writer: &mut Writer, terms: &StationTerms) {
    writer.u32(codec::to_u32(terms.len()));
    for row in terms.rows() {
        writer.u8(u8::try_from(row.number.len()).expect("a station number should be short"));
        writer.bytes(row.number.as_bytes());
        writer.f64(row.term);
    }
}

/// Reads what [`write()`] wrote.
pub(crate) fn read(reader: &mut Reader<'_>) -> Result<StationTerms, FormatError> {
    let count = codec::to_usize(u64::from(reader.u32()?))?;
    if count > station_terms::MAX_ROWS {
        return Err(FormatError::LimitExceeded {
            what: "rows in the station term table",
        });
    }
    // Not reserved: the count may promise more rows than the bytes hold.
    let mut rows = Vec::new();
    for _ in 0..count {
        let length = usize::from(reader.u8()?);
        let number =
            str::from_utf8(reader.bytes(length)?).map_err(|_| FormatError::InvalidStationTerms)?;
        rows.push(Row {
            number: number.to_owned(),
            term: reader.f64()?,
        });
    }
    StationTerms::from_rows(rows).ok_or(FormatError::InvalidStationTerms)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: [(&[u8], f64); 3] = [(b"0990003", 0.25), (b"9990001", -0.0), (b"9990002", -1.5)];

    /// Returns a section that declares `count` rows and has `rows`.
    fn section(count: u32, rows: &[(&[u8], f64)]) -> Vec<u8> {
        let mut writer = Writer::new();
        writer.u32(count);
        for &(number, term) in rows {
            writer.u8(u8::try_from(number.len()).expect("the length should fit in u8"));
            writer.bytes(number);
            writer.f64(term);
        }
        writer.into_bytes()
    }

    fn read_error(bytes: &[u8]) -> FormatError {
        super::read(&mut Reader::new(bytes)).expect_err("the table should be rejected")
    }

    #[test]
    fn reads_a_section_written_by_hand() {
        let bytes = section(3, &ROWS);
        let mut reader = Reader::new(&bytes);
        let terms = super::read(&mut reader).expect("the table should be valid");

        assert_eq!(reader.finish(), Ok(()));
        assert_eq!(terms.len(), 3);
        assert_eq!(terms.get("0990003"), Some(0.25));
        assert_eq!(
            terms.get("9990001").map(f64::to_bits),
            Some((-0.0_f64).to_bits())
        );
        assert_eq!(terms.get("9990002"), Some(-1.5));
    }

    #[test]
    fn writes_the_rows_in_order() {
        let terms =
            StationTerms::parse("number,station_term\n9990002,-1.5\n0990003,0.25\n9990001,-0.0\n")
                .expect("the table should be valid");
        let mut writer = Writer::new();
        super::write(&mut writer, &terms);
        assert_eq!(writer.into_bytes(), section(3, &ROWS));
    }

    #[test]
    fn orders_the_numbers_by_their_bytes() {
        const ORDERED: [(&[u8], f64); 6] = [
            (b"01", 0.1),
            (b"1", 0.2),
            (b"10", 0.3),
            (b"2", 0.4),
            (b"A", 0.5),
            (b"a", 0.6),
        ];
        let bytes = section(6, &ORDERED);
        let terms = super::read(&mut Reader::new(&bytes)).expect("the table should be valid");
        assert_eq!(terms.get("10"), Some(0.3));
        let parsed = StationTerms::parse(
            "number,station_term\na,0.6\nA,0.5\n2,0.4\n10,0.3\n1,0.2\n01,0.1\n",
        )
        .expect("the table should be valid");
        let mut writer = Writer::new();
        super::write(&mut writer, &parsed);
        assert_eq!(writer.into_bytes(), bytes);

        for first in 0..ORDERED.len() - 1 {
            let mut swapped = ORDERED;
            swapped.swap(first, first + 1);
            assert_eq!(
                read_error(&section(6, &swapped)),
                FormatError::InvalidStationTerms,
                "{swapped:?}"
            );
        }
    }

    #[test]
    fn round_trips_a_table_at_the_limits() {
        let rows: Vec<Row> = (0..65_536)
            .map(|index| Row {
                number: format!("{index:032}"),
                term: f64::from(index),
            })
            .collect();
        let terms = StationTerms::from_rows(rows).expect("the table should be valid");
        let mut writer = Writer::new();
        super::write(&mut writer, &terms);
        let bytes = writer.into_bytes();

        let mut reader = Reader::new(&bytes);
        let again = super::read(&mut reader).expect("the table should be valid");
        assert_eq!(reader.finish(), Ok(()));
        assert!(again == terms, "the table read back differs");
    }

    #[test]
    fn rejects_more_rows_than_the_limit() {
        let limit = FormatError::LimitExceeded {
            what: "rows in the station term table",
        };
        assert_eq!(read_error(&section(65_537, &ROWS)), limit);
        assert_eq!(read_error(&section(u32::MAX, &ROWS)), limit);
    }

    #[test]
    fn rejects_rows_beyond_the_bytes() {
        assert_eq!(read_error(&section(4, &ROWS)), FormatError::Truncated);
        assert_eq!(read_error(&section(65_536, &[])), FormatError::Truncated);
        let bytes = section(3, &ROWS);
        assert_eq!(
            read_error(&bytes[..bytes.len() - 1]),
            FormatError::Truncated
        );
    }

    #[test]
    fn rejects_a_table_without_rows() {
        assert_eq!(
            read_error(&section(0, &[])),
            FormatError::InvalidStationTerms
        );
    }

    #[test]
    fn rejects_rows_out_of_order() {
        for rows in [
            [ROWS[1], ROWS[0], ROWS[2]],
            [ROWS[0], ROWS[2], ROWS[1]],
            [ROWS[0], ROWS[0], ROWS[1]],
            [ROWS[0], ROWS[1], ROWS[1]],
        ] {
            assert_eq!(
                read_error(&section(3, &rows)),
                FormatError::InvalidStationTerms,
                "{rows:?}"
            );
        }
    }

    #[test]
    fn rejects_a_term_that_is_not_finite() {
        for term in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                read_error(&section(1, &[(b"9990001", term)])),
                FormatError::InvalidStationTerms,
                "{term}"
            );
        }
    }

    #[test]
    fn rejects_an_invalid_number() {
        let too_long = [b'9'; 33];
        for number in [&b""[..], b"999 001", b"999-001", b"\xff", &too_long] {
            assert_eq!(
                read_error(&section(1, &[(number, 0.1)])),
                FormatError::InvalidStationTerms,
                "{number:?}"
            );
        }
    }
}
