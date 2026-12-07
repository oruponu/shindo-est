// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using System.Runtime.InteropServices;
using ShindoEst.TestSupport;

namespace ShindoEst.PackageCheck;

/// <summary>
/// Checks the ShindoEst package restored from the local feed: its native library loads, runs on
/// the architecture in SHINDO_EST_EXPECTED_ARCH, and predicts every row of the bundle's
/// expected.csv.
/// </summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length != 1)
        {
            Console.Error.WriteLine("usage: ShindoEst.PackageCheck <bundle directory>");
            return 2;
        }
        string bundle = args[0];

        string? expected = Environment.GetEnvironmentVariable("SHINDO_EST_EXPECTED_ARCH");
        Architecture? want = expected switch
        {
            "x64" => Architecture.X64,
            "arm64" => Architecture.Arm64,
            _ => null,
        };
        if (want is null)
        {
            Console.Error.WriteLine(
                "package check: SHINDO_EST_EXPECTED_ARCH must be x64 or arm64, not " +
                $"\"{expected}\"");
            return 1;
        }

        Console.WriteLine($"abi version: {Library.AbiVersion}");
        Console.WriteLine($"version: {Library.Version}");
        Console.WriteLine($"process architecture: {RuntimeInformation.ProcessArchitecture}");
        Console.WriteLine($"runtime identifier: {RuntimeInformation.RuntimeIdentifier}");
        if (Library.AbiVersion != Library.SupportedAbiVersion)
        {
            Console.Error.WriteLine(
                $"package check: ABI version {Library.AbiVersion}, expected " +
                $"{Library.SupportedAbiVersion}");
            return 1;
        }
        if (RuntimeInformation.ProcessArchitecture != want)
        {
            Console.Error.WriteLine(
                $"package check: the process runs on {RuntimeInformation.ProcessArchitecture}, " +
                $"expected {want}");
            return 1;
        }

        using var model = Model.Open(Path.Combine(bundle, "model.bin"));
        var calls = ExpectedCsv.Parse(File.ReadAllText(Path.Combine(bundle, "expected.csv")));
        int rowCount = 0;
        for (int c = 0; c < calls.Count; c++)
        {
            var rows = CallInputs.Rotated(calls[c].Rows, c);
            var results = model.Predict(
                CallInputs.HypocenterOf(calls[c]), CallInputs.SitesOf(rows), calls[c].Offset);

            string? mismatch = ExpectedCsv.FirstMismatch(c, rows, results);
            if (mismatch is not null)
            {
                Console.Error.WriteLine($"package check: {mismatch}");
                return 1;
            }
            rowCount += rows.Count;
        }
        if (rowCount == 0)
        {
            Console.Error.WriteLine("package check: expected.csv has no rows");
            return 1;
        }

        Console.WriteLine($"package check: ok ({rowCount} rows)");
        return 0;
    }
}
