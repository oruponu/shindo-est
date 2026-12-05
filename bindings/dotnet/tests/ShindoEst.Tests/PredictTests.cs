// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using ShindoEst.TestSupport;

namespace ShindoEst.Tests;

[TestClass]
public class PredictTests
{
    private const int NoIntensityClass = -1;

    private static readonly Hypocenter _valid = new(35.0, 140.0, 80.0, 6.5);
    private static readonly Site[] _oneSite = [new(35.02, 140.02, 1.0)];

    private static List<ExpectedCsv.Row> Rotated(IReadOnlyList<ExpectedCsv.Row> rows, int by)
    {
        int shift = by % rows.Count;
        return rows.Skip(shift).Concat(rows.Take(shift)).ToList();
    }

    [TestMethod]
    public void PredictionsMatchExpectedCsv()
    {
        using var model = Model.Open("model.bin");

        var calls = Fixtures.Calls();
        for (int c = 0; c < calls.Count; c++)
        {
            // Rotating the sites by the call's index makes a binding that reuses the sites of
            // an earlier call fail.
            var rows = Rotated(calls[c].Rows, c);
            var results = model.Predict(
                Fixtures.HypocenterOf(calls[c]), Fixtures.SitesOf(rows), offset: calls[c].Offset);

            Assert.IsNull(ExpectedCsv.FirstMismatch(c, rows, results));
        }
    }

    [TestMethod]
    public void ExpectedCsvHasRowsWithoutValues()
    {
        using var model = Model.Open("model.bin");
        int rowsWithoutValues = 0;

        foreach (var call in Fixtures.Calls())
        {
            var results = model.Predict(
                Fixtures.HypocenterOf(call), Fixtures.SitesOf(call.Rows), offset: call.Offset);
            for (int r = 0; r < call.Rows.Count; r++)
            {
                if (double.IsNaN(call.Rows[r].Instrumental))
                {
                    rowsWithoutValues++;
                    Assert.AreEqual(NoIntensityClass, call.Rows[r].IntensityClass);
                    Assert.IsTrue(double.IsNaN(results[r].Instrumental));
                    Assert.AreEqual(NoIntensityClass, results[r].IntensityClass);
                }
            }
        }

        Assert.IsGreaterThan(0, rowsWithoutValues);
    }

    [TestMethod]
    public void NoSitesGiveNoResults()
    {
        using var model = Model.Open("model.bin");

        Assert.IsEmpty(model.Predict(_valid, ReadOnlySpan<Site>.Empty));
    }

    [TestMethod]
    public void InvalidHypocentersAndOffsetsThrowInputException()
    {
        using var model = Model.Open("model.bin");
        (Hypocenter Hypocenter, double Offset, int Code)[] cases =
        [
            (_valid with { Latitude = 91.0 }, 0.0, 10),
            (_valid with { Longitude = 181.0 }, 0.0, 11),
            (_valid with { Depth = -1.0 }, 0.0, 12),
            (_valid with { Magnitude = double.PositiveInfinity }, 0.0, 13),
            (_valid, double.NaN, 14),
        ];

        foreach (var (hypocenter, offset, code) in cases)
        {
            var error = Assert.ThrowsExactly<InputException>(
                () => model.Predict(hypocenter, _oneSite, offset));
            Assert.AreEqual(code, error.ErrorCode, error.Message);
        }
    }

    [TestMethod]
    public void NegativeMaxThreadsThrows()
    {
        using var model = Model.Open("model.bin");

        Assert.ThrowsExactly<ArgumentOutOfRangeException>(
            () => model.Predict(_valid, _oneSite, maxThreads: -1));
    }

    [TestMethod]
    public void ResultsDoNotDependOnMaxThreads()
    {
        using var model = Model.Open("model.bin");
        var call = Fixtures.Calls()[0];
        var sites = Fixtures.SitesOf(call.Rows);

        var hypocenter = Fixtures.HypocenterOf(call);
        var one = model.Predict(hypocenter, sites, call.Offset, maxThreads: 1);
        var automatic = model.Predict(hypocenter, sites, call.Offset, maxThreads: 0);

        Assert.IsNull(ExpectedCsv.FirstMismatch(0, call.Rows, one));
        Assert.IsNull(ExpectedCsv.FirstMismatch(0, call.Rows, automatic));
    }
}
