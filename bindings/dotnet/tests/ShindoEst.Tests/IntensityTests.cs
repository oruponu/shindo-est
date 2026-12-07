// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Linq;
using System.Runtime.InteropServices;
using Microsoft.VisualStudio.TestTools.UnitTesting;

namespace ShindoEst.Tests;

[TestClass]
public class IntensityTests
{
    [TestMethod]
    public void ClassesFollowTheLowerBounds()
    {
        Assert.AreEqual(-1, Intensity.ClassOf(double.NaN));
        Assert.AreEqual(-1, Intensity.ClassOf(-double.NaN));
        (double Value, int Class)[] cases = [
            (0.49, 0), (0.5, 1), (4.5, 5), (4.9999, 5), (5.0, 6), (6.5, 9), (-1.0, 0),
            (0.0, 0), (-0.0, 0), (1.49, 1), (4.95, 5), (9.0, 9),
            (double.NegativeInfinity, 0), (double.PositiveInfinity, 9),
        ];
        foreach (var (value, expected) in cases)
        {
            Assert.AreEqual(expected, Intensity.ClassOf(value), $"{value}");
        }
    }

    [TestMethod]
    public void BoundariesBelongToTheUpperClass()
    {
        (double Bound, int Below, int From)[] bounds = [
            (0.5, 0, 1), (1.5, 1, 2), (2.5, 2, 3), (3.5, 3, 4), (4.5, 4, 5), (5.0, 5, 6),
            (5.5, 6, 7), (6.0, 7, 8), (6.5, 8, 9),
        ];
        foreach (var (bound, below, from) in bounds)
        {
            Assert.AreEqual(below, Intensity.ClassOf(Math.BitDecrement(bound)), $"below {bound}");
            Assert.AreEqual(from, Intensity.ClassOf(bound), $"{bound}");
            Assert.AreEqual(from, Intensity.ClassOf(Math.BitIncrement(bound)), $"above {bound}");
        }
    }

    [TestMethod]
    public void ErrorMessagesDescribeEachCode()
    {
        const string Unknown = "unknown error code";
        Assert.AreEqual(Unknown, Message(1000));
        Assert.AreEqual(Unknown, Message(-1));
        int[] codes = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 20, 21, 30, 31, 32, 33, 99];
        foreach (int code in codes)
        {
            Assert.AreNotEqual(Unknown, Message(code), $"code {code}");
        }
        Assert.HasCount(codes.Length, codes.Select(Message).Distinct());
    }

    [TestMethod]
    public void LabelsAndMessagesSurviveRepeatedCalls()
    {
        string?[] labels = [null, "0", "1", "2", "3", "4", "5-", "5+", "6-", "6+", "7", null];
        string version = Library.Version;
        for (int round = 0; round < 1000; round++)
        {
            for (int c = -1; c <= 10; c++)
            {
                Assert.AreEqual(labels[c + 1], Intensity.Label(c), $"class {c}");
            }
            for (int code = 0; code <= 100; code++)
            {
                Assert.IsFalse(string.IsNullOrEmpty(Message(code)), $"code {code}");
            }
            Assert.AreEqual(version, Library.Version);
        }
    }

    private static string? Message(int code)
    {
        return Marshal.PtrToStringUTF8(Native.ErrorMessage(code));
    }
}
