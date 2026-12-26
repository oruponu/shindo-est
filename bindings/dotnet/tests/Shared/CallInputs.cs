// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.Linq;

namespace ShindoEst.TestSupport;

/// <summary>
/// Builds the arguments of <see cref="Model.Predict"/> from the calls of expected.csv. Shared by
/// the tests and the package check, so it does not depend on a test framework.
/// </summary>
internal static class CallInputs
{
    internal static Hypocenter HypocenterOf(ExpectedCsv.Call call)
    {
        return new Hypocenter(call.Latitude, call.Longitude, call.Depth, call.Magnitude);
    }

    /// <summary>The sites of <paramref name="rows"/>, in order.</summary>
    internal static Site[] SitesOf(IEnumerable<ExpectedCsv.Row> rows)
    {
        return rows.Select(
                row => new Site(
                    row.SiteLatitude, row.SiteLongitude, row.SiteArv, row.SiteStationTerm))
            .ToArray();
    }

    /// <summary>
    /// Returns <paramref name="rows"/> rotated left by <paramref name="by"/> places. Rotating
    /// the sites of each call by its index makes a binding that reuses the sites of an earlier
    /// call fail.
    /// </summary>
    internal static List<ExpectedCsv.Row> Rotated(IReadOnlyList<ExpectedCsv.Row> rows, int by)
    {
        int shift = by % rows.Count;
        return rows.Skip(shift).Concat(rows.Take(shift)).ToList();
    }
}
