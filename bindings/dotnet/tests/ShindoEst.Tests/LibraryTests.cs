// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace ShindoEst.Tests;

[TestClass]
public class LibraryTests
{
    [TestMethod]
    public void AbiVersionIsSupported()
    {
        Assert.AreEqual(Library.SupportedAbiVersion, Library.AbiVersion);
    }

    [TestMethod]
    public void NativeVersionMatchesTheAssemblyVersion()
    {
        string? informational = typeof(Library).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion;
        Assert.IsNotNull(informational);
        string expected = informational.Split('+')[0];
        Assert.AreEqual("0.1.0", expected);
        Assert.AreEqual(expected, Library.Version);
    }

    [TestMethod]
    public void AnotherAbiVersionIsRejected()
    {
        var error = Assert.ThrowsExactly<IncompatibleLibraryException>(
            () => Library.CheckAbiVersion(2));
        Assert.AreEqual(2, error.ActualAbiVersion);
        StringAssert.Contains(error.Message, "ABI version 2");
        StringAssert.Contains(error.Message, "supports ABI version 1");
        StringAssert.Contains(error.Message, "shindo_est_ffi");
        Library.CheckAbiVersion(1);
    }

    [TestMethod]
    public void RunsOnTheExpectedArchitecture()
    {
        string? expected = Environment.GetEnvironmentVariable("SHINDO_EST_EXPECTED_ARCH");
        if (string.IsNullOrEmpty(expected))
        {
            // CI must set it, or a skipped test would leave the architecture unchecked.
            if (Environment.GetEnvironmentVariable("GITHUB_ACTIONS") == "true")
            {
                Assert.Fail("SHINDO_EST_EXPECTED_ARCH is not set in GitHub Actions.");
            }
            Assert.Inconclusive("SHINDO_EST_EXPECTED_ARCH is not set.");
        }
        Architecture want = expected switch
        {
            "x64" => Architecture.X64,
            "arm64" => Architecture.Arm64,
            _ => throw new AssertFailedException($"Unknown SHINDO_EST_EXPECTED_ARCH: {expected}"),
        };
        Assert.AreEqual(want, RuntimeInformation.ProcessArchitecture);
    }
}
