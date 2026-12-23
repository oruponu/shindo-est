// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using ShindoEst.TestSupport;

namespace ShindoEst.Tests;

[TestClass]
public class PredictTests
{
    private const int NoIntensityClass = -1;

    private static readonly Hypocenter _valid = new(35.0, 140.0, 80.0, 6.5);
    private static readonly Site[] _oneSite = [new(35.02, 140.02, 1.0)];

    [TestMethod]
    [DataRow("model.bin", "expected.csv")]
    [DataRow(Fixtures.StationTermModel, Fixtures.StationTermExpected)]
    public void PredictionsMatchExpectedCsv(string modelFile, string expectedFile)
    {
        using var model = Model.Open(modelFile);

        var calls = Fixtures.Calls(expectedFile);
        for (int c = 0; c < calls.Count; c++)
        {
            var rows = CallInputs.Rotated(calls[c].Rows, c);
            var results = model.Predict(
                CallInputs.HypocenterOf(calls[c]), CallInputs.SitesOf(rows),
                offset: calls[c].Offset);

            Assert.IsNull(ExpectedCsv.FirstMismatch(c, rows, results));
        }
    }

    [TestMethod]
    [DataRow("model.bin", "expected.csv")]
    [DataRow(Fixtures.StationTermModel, Fixtures.StationTermExpected)]
    public void ExpectedCsvHasRowsWithoutValues(string modelFile, string expectedFile)
    {
        using var model = Model.Open(modelFile);
        int rowsWithoutValues = 0;

        foreach (var call in Fixtures.Calls(expectedFile))
        {
            var results = model.Predict(
                CallInputs.HypocenterOf(call), CallInputs.SitesOf(call.Rows), offset: call.Offset);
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
    public void ASiteWithoutAStationTermHasStationTerm0()
    {
        Assert.IsTrue(ExpectedCsv.SameBits(0.0, _oneSite[0].StationTerm));
    }

    [TestMethod]
    [DataRow("model.bin")]
    [DataRow(Fixtures.StationTermModel)]
    public void ANaNStationTermIsInvalidInput(string modelFile)
    {
        using var model = Model.Open(modelFile);
        Site[] sites = [_oneSite[0], _oneSite[0] with { StationTerm = double.NaN }];

        var results = model.Predict(_valid, sites);

        // Every model checks the station term, whether it takes it or not.
        Assert.AreEqual(SiteStatus.Ok, results[0].Status);
        Assert.AreEqual(SiteStatus.InvalidInput, results[1].Status);
        Assert.AreEqual(NoIntensityClass, results[1].IntensityClass);
        Assert.IsTrue(double.IsNaN(results[1].Instrumental));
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
            // As in the C ABI and Python, no sites do not skip the checks.
            var noSitesError = Assert.ThrowsExactly<InputException>(
                () => model.Predict(hypocenter, ReadOnlySpan<Site>.Empty, offset));
            Assert.AreEqual(code, noSitesError.ErrorCode, noSitesError.Message);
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
        var sites = CallInputs.SitesOf(call.Rows);

        var hypocenter = CallInputs.HypocenterOf(call);
        var one = model.Predict(hypocenter, sites, call.Offset, maxThreads: 1);
        var automatic = model.Predict(hypocenter, sites, call.Offset, maxThreads: 0);

        Assert.IsNull(ExpectedCsv.FirstMismatch(0, call.Rows, one));
        Assert.IsNull(ExpectedCsv.FirstMismatch(0, call.Rows, automatic));
    }
}
