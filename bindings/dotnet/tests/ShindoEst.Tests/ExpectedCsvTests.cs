// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.IO;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using ShindoEst.TestSupport;

namespace ShindoEst.Tests;

[TestClass]
public class ExpectedCsvTests
{
    private const int CallCount = 5;
    private const int SitesPerCall = 6;

    [TestMethod]
    public void ReadsEveryCallOfExpectedCsv()
    {
        var calls = ExpectedCsv.Parse(LfText());

        Assert.HasCount(CallCount, calls);
        for (int index = 0; index < calls.Count; index++)
        {
            Assert.HasCount(SitesPerCall, calls[index].Rows, $"call {index}");
        }
    }

    [TestMethod]
    public void ReaderAcceptsCrlf()
    {
        string lf = LfText();
        string crlf = lf.Replace("\n", "\r\n");

        var fromLf = ExpectedCsv.Parse(lf);
        var fromCrlf = ExpectedCsv.Parse(crlf);

        Assert.HasCount(fromLf.Count, fromCrlf);
        for (int c = 0; c < fromLf.Count; c++)
        {
            AssertSameBits(Inputs(fromLf[c]), Inputs(fromCrlf[c]), $"call {c}");
            Assert.HasCount(fromLf[c].Rows.Count, fromCrlf[c].Rows, $"call {c}");
            for (int r = 0; r < fromLf[c].Rows.Count; r++)
            {
                ExpectedCsv.Row left = fromLf[c].Rows[r];
                ExpectedCsv.Row right = fromCrlf[c].Rows[r];
                string where = $"call {c}, row {r}";
                Assert.AreEqual(left.Status, right.Status, where);
                Assert.AreEqual(left.IntensityClass, right.IntensityClass, where);
                AssertSameBits(Values(left), Values(right), where);
            }
        }
    }

    [TestMethod]
    public void ReaderRejectsARepeatedColumn()
    {
        string lf = LfText();
        int end = lf.IndexOf('\n');
        string text = lf[..end] + ",probability" + lf[end..];

        var error = Assert.ThrowsExactly<InvalidDataException>(() => ExpectedCsv.Parse(text));

        StringAssert.Contains(
            error.Message, "line 1 of expected.csv has 2 columns named probability");
    }

    private static string LfText()
    {
        return File.ReadAllText("expected.csv").Replace("\r\n", "\n");
    }

    private static double[] Inputs(ExpectedCsv.Call call)
    {
        return [call.Latitude, call.Longitude, call.Depth, call.Magnitude, call.Offset];
    }

    private static double[] Values(ExpectedCsv.Row row)
    {
        return
        [
            row.SiteLatitude, row.SiteLongitude, row.SiteArv, row.Instrumental, row.Probability,
            row.Regression,
        ];
    }

    private static void AssertSameBits(double[] left, double[] right, string where)
    {
        for (int i = 0; i < left.Length; i++)
        {
            Assert.IsTrue(ExpectedCsv.SameBits(left[i], right[i]), $"{where}, value {i}");
        }
    }
}
