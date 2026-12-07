// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Collections.Generic;
using System.IO;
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
}
