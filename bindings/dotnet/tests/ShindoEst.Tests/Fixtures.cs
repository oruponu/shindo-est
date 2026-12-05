// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.IO;
using System.Linq;
using ShindoEst.TestSupport;

namespace ShindoEst.Tests;

/// <summary>Reads the fixture files the test project copies to its output folder.</summary>
internal static class Fixtures
{
    /// <summary>The calls of expected.csv.</summary>
    internal static IReadOnlyList<ExpectedCsv.Call> Calls()
    {
        return ExpectedCsv.Parse(File.ReadAllText("expected.csv"));
    }

    internal static Hypocenter HypocenterOf(ExpectedCsv.Call call)
    {
        return new Hypocenter(call.Latitude, call.Longitude, call.Depth, call.Magnitude);
    }

    internal static Site[] SitesOf(IEnumerable<ExpectedCsv.Row> rows)
    {
        return rows.Select(row => new Site(row.SiteLatitude, row.SiteLongitude, row.SiteArv))
            .ToArray();
    }
}
