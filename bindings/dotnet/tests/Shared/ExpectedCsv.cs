// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace ShindoEst.TestSupport;

/// <summary>
/// Reads the expected.csv files of tests/fixtures and compares predictions with them, by the
/// same rules as tests/rust/expected_csv.rs. Shared by the tests and the package check, so it
/// does not depend on a test framework.
/// </summary>
internal static class ExpectedCsv
{
    /// <summary>One call of expected.csv: a hypocenter and offset with its sites.</summary>
    internal sealed record Call(
        double Latitude, double Longitude, double Depth, double Magnitude, double Offset,
        IReadOnlyList<Row> Rows);

    /// <summary>
    /// One site of a call, with its expected prediction. <paramref name="SiteStationTerm"/> is 0
    /// in a file without the column, whose models do not take it.
    /// </summary>
    internal sealed record Row(
        double SiteLatitude, double SiteLongitude, double SiteArv, double SiteStationTerm,
        int Status, int IntensityClass, double Instrumental, double Probability,
        double Regression);

    /// <summary>
    /// Reads the calls of <paramref name="text"/>, in order. Consecutive rows whose hypocenter
    /// and offset have the same bits belong to one call.
    /// </summary>
    /// <exception cref="InvalidDataException">
    /// A column other than site_station_term is missing, a column is repeated in the header, or
    /// a value cannot be read.
    /// </exception>
    internal static IReadOnlyList<Call> Parse(string text)
    {
        string[] lines = text.Split('\n').Select(line => line.TrimEnd('\r')).ToArray();
        string[] header = lines[0].Split(',');
        var calls = new List<(Call Call, List<Row> Rows)>();
        for (int index = 1; index < lines.Length; index++)
        {
            if (lines[index].Length == 0)
            {
                continue;
            }
            var fields = new Fields(header, lines[index].Split(','), index + 1);
            var call = new Call(
                fields.Number("hypocenter_latitude"), fields.Number("hypocenter_longitude"),
                fields.Number("hypocenter_depth"), fields.Number("hypocenter_magnitude"),
                fields.Number("offset"), []);
            var row = new Row(
                fields.Number("site_latitude"), fields.Number("site_longitude"),
                fields.Number("site_arv"), fields.NumberOr("site_station_term", 0.0),
                fields.Integer("status"), fields.Integer("intensity_class"),
                fields.Number("instrumental"), fields.Number("probability"),
                fields.Number("regression"));
            if (calls.Count > 0 && SameCall(calls[^1].Call, call))
            {
                calls[^1].Rows.Add(row);
            }
            else
            {
                calls.Add((call, [row]));
            }
        }
        return calls.Select(entry => entry.Call with { Rows = entry.Rows }).ToList();
    }

    /// <summary>Returns whether the values have the same bits, or are both NaN.</summary>
    internal static bool SameBits(double left, double right)
    {
        return BitConverter.DoubleToInt64Bits(left) == BitConverter.DoubleToInt64Bits(right)
            || (double.IsNaN(left) && double.IsNaN(right));
    }

    /// <summary>
    /// Compares the results of one call with its expected rows, which are in the order of the
    /// sites that were predicted. Returns a message that names the first difference, with the
    /// call and row, or null if there is none.
    /// </summary>
    internal static string? FirstMismatch(
        int callIndex, IReadOnlyList<Row> rows, IReadOnlyList<SiteResult> results)
    {
        if (results.Count != rows.Count)
        {
            return $"call {callIndex}: {results.Count} results for {rows.Count} rows";
        }
        for (int rowIndex = 0; rowIndex < rows.Count; rowIndex++)
        {
            Row row = rows[rowIndex];
            SiteResult result = results[rowIndex];
            string where = $"call {callIndex}, row {rowIndex}";
            if ((int)result.Status != row.Status)
            {
                return $"{where}, status: {(int)result.Status} and {row.Status}";
            }
            if (result.IntensityClass != row.IntensityClass)
            {
                return $"{where}, intensity class: {result.IntensityClass} and " +
                    $"{row.IntensityClass}";
            }
            (string Name, double Actual, double Expected)[] values =
            [
                ("instrumental", result.Instrumental, row.Instrumental),
                ("probability", result.Probability, row.Probability),
                ("regression", result.Regression, row.Regression),
            ];
            foreach (var (name, actual, expected) in values)
            {
                if (!SameBits(actual, expected))
                {
                    return string.Create(
                        CultureInfo.InvariantCulture,
                        $"{where}, {name}: {actual:R} and {expected:R}");
                }
            }
        }
        return null;
    }

    private static bool SameCall(Call left, Call right)
    {
        double[] leftInputs =
            [left.Latitude, left.Longitude, left.Depth, left.Magnitude, left.Offset];
        double[] rightInputs =
            [right.Latitude, right.Longitude, right.Depth, right.Magnitude, right.Offset];
        return leftInputs.Zip(rightInputs).All(
            pair => BitConverter.DoubleToInt64Bits(pair.First)
                == BitConverter.DoubleToInt64Bits(pair.Second));
    }

    private sealed class Fields(string[] header, string[] values, int lineNumber)
    {
        internal double Number(string column)
        {
            string text = Text(column);
            if (!double.TryParse(
                    text, NumberStyles.Float, CultureInfo.InvariantCulture, out double value))
            {
                throw new InvalidDataException(
                    $"line {lineNumber}, {column}: \"{text}\" is not a number");
            }
            return value;
        }

        internal double NumberOr(string column, double fallback)
        {
            return header.Contains(column) ? Number(column) : fallback;
        }

        internal int Integer(string column)
        {
            string text = Text(column);
            if (!int.TryParse(
                    text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture,
                    out int value))
            {
                throw new InvalidDataException(
                    $"line {lineNumber}, {column}: \"{text}\" is not an integer");
            }
            return value;
        }

        private string Text(string column)
        {
            int count = header.Count(name => name == column);
            if (count == 0)
            {
                throw new InvalidDataException($"line 1 of expected.csv has no column {column}");
            }
            if (count > 1)
            {
                throw new InvalidDataException(
                    $"line 1 of expected.csv has {count} columns named {column}");
            }
            int index = Array.IndexOf(header, column);
            if (index >= values.Length)
            {
                throw new InvalidDataException(
                    $"line {lineNumber} of expected.csv has no {column}");
            }
            return values[index];
        }
    }
}
