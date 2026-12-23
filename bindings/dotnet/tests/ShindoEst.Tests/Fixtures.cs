// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.IO;
using ShindoEst.TestSupport;

namespace ShindoEst.Tests;

/// <summary>Reads the fixture files the test project copies to its output folder.</summary>
internal static class Fixtures
{
    /// <summary>
    /// The model file of layout 2, which uses station terms: a copy of
    /// tests/fixtures/station-term-bundle/model.bin. model.bin is the one of layout 1.
    /// </summary>
    internal const string StationTermModel = "station-term-model.bin";

    /// <summary>The expected.csv of <see cref="StationTermModel"/>.</summary>
    internal const string StationTermExpected = "station-term-expected.csv";

    /// <summary>The calls of <paramref name="file"/>, by default those of model.bin.</summary>
    internal static IReadOnlyList<ExpectedCsv.Call> Calls(string file = "expected.csv")
    {
        return ExpectedCsv.Parse(File.ReadAllText(file));
    }
}
