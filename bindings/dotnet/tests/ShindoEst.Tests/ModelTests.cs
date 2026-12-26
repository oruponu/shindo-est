// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Microsoft.VisualStudio.TestTools.UnitTesting;
using ShindoEst.TestSupport;

namespace ShindoEst.Tests;

[TestClass]
public class ModelTests
{
    // The manifest of tests/fixtures/bundle/model.bin, as crates/shindo-est-ffi/tests/abi.rs
    // expects it.
    private const string ExpectedManifest =
        "model_id=synthetic-fixture\n" +
        "feature_version=1\n" +
        "feature_names=mj depth qlat qlon slat slon log_hypo epi az_sin az_cos log_arv slab_top " +
        "updip path_frac\n" +
        "hurdle_felt_probability=0.35\n" +
        "hurdle_felt_floor=0.5\n" +
        "hurdle_unfelt_ceiling=0.49\n" +
        "hurdle_logit_per_intensity=1.5\n" +
        "arv_source=None; the fixture has no site data\n" +
        "training_period=None; the trees were written by hand\n" +
        "training_conditions=None; the trees were written by hand\n" +
        "source=Trees and slab grids written by hand for this repository\n";

    [TestMethod]
    public void OpensAFileAndBytes()
    {
        using var fromFile = Model.Open("model.bin");
        using var fromBytes = Model.FromBytes(File.ReadAllBytes("model.bin"));

        foreach (var model in new[] { fromFile, fromBytes })
        {
            Assert.AreEqual("synthetic-fixture", model.ModelId);
            Assert.AreEqual(ExpectedManifest, model.Manifest);
        }
    }

    [TestMethod]
    public void BytesThatAreNotAModelThrowModelFileException()
    {
        var notAModel = Assert.ThrowsExactly<ModelFileException>(
            () => Model.FromBytes(new byte[16]));
        Assert.AreEqual(30, notAModel.ErrorCode);

        byte[] bytes = File.ReadAllBytes("model.bin");
        var truncated = Assert.ThrowsExactly<ModelFileException>(
            () => Model.FromBytes(bytes.AsSpan(0, bytes.Length - 1)));
        Assert.AreEqual(33, truncated.ErrorCode);
    }

    [TestMethod]
    public void MissingFileThrowsIoException()
    {
        string path = Path.Combine(Path.GetTempPath(), "shindo-est-missing", "model.bin");

        var error = Assert.ThrowsExactly<IOException>(() => Model.Open(path));

        StringAssert.StartsWith(error.Message, path + ": ");
    }

    [TestMethod]
    public void PredictAfterDisposeThrows()
    {
        var call = Fixtures.Calls()[0];
        var sites = CallInputs.SitesOf(call.Rows);
        var model = Model.Open("model.bin");

        model.Dispose();
        model.Dispose();

        Assert.ThrowsExactly<ObjectDisposedException>(
            () => model.Predict(CallInputs.HypocenterOf(call), sites));
        Assert.ThrowsExactly<ObjectDisposedException>(
            () => model.Predict(CallInputs.HypocenterOf(call), ReadOnlySpan<Site>.Empty));
        Assert.AreEqual("synthetic-fixture", model.ModelId);
        Assert.AreEqual(ExpectedManifest, model.Manifest);
    }

    [TestMethod]
    public void PredictAfterDisposeThrowsWhileACallHoldsTheHandle()
    {
        var call = Fixtures.Calls()[0];
        var sites = CallInputs.SitesOf(call.Rows);
        var model = Model.Open("model.bin");
        bool added = false;

        // A reference on the handle stands in for a prediction in flight: the handle stays
        // open after Dispose, so IsClosed is false.
        model.Handle.DangerousAddRef(ref added);
        try
        {
            model.Dispose();

            Assert.IsFalse(model.Handle.IsClosed);
            Assert.ThrowsExactly<ObjectDisposedException>(
                () => model.Predict(CallInputs.HypocenterOf(call), sites));
            Assert.ThrowsExactly<ObjectDisposedException>(
                () => model.Predict(CallInputs.HypocenterOf(call), ReadOnlySpan<Site>.Empty));
        }
        finally
        {
            model.Handle.DangerousRelease();
        }
    }

    [TestMethod]
    public void APathWithNulIsRejected()
    {
        string folder = Directory.CreateTempSubdirectory("shindo-est-").FullName;
        try
        {
            string path = Path.Combine(folder, "model.bin");
            File.Copy("model.bin", path);

            Assert.ThrowsExactly<ArgumentException>(() => Model.Open(path + "\0suffix"));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [TestMethod]
    public void StationTermsComeFromTheTable()
    {
        using var model = Model.Open(Fixtures.StationTermModel);
        // The table of tests/fixtures/station-term-bundle/station_terms.csv, and numbers it lacks.
        (string Number, double Term)[] cases =
        [
            ("9990001", 0.4),
            ("9990002", -0.3),
            ("0990003", 0.125),
            ("99900", -0.0),
            ("990003", 0.0),
            ("9990009", 0.0),
            ("", 0.0),
            // The lookup neither trims nor normalizes the number.
            (" 9990001", 0.0),
            ("9990001 ", 0.0),
            ("\uFF19\uFF19\uFF19\uFF10\uFF10\uFF10\uFF11", 0.0),
        ];

        foreach (var (number, term) in cases)
        {
            double actual = model.StationTerm(number);
            Assert.IsTrue(ExpectedCsv.SameBits(term, actual), $"\"{number}\": {actual}");
        }
    }

    [TestMethod]
    public void StationTermsAre0WithoutATable()
    {
        using var model = Model.Open("model.bin");

        foreach (string number in new[] { "9990001", "99900", "" })
        {
            double actual = model.StationTerm(number);
            Assert.IsTrue(ExpectedCsv.SameBits(0.0, actual), $"\"{number}\": {actual}");
        }
    }

    [TestMethod]
    public void AStationNumberWithNulHasNoStationTerm()
    {
        using var model = Model.Open(Fixtures.StationTermModel);

        // The C function would read only "9990001", whose station term is 0.4.
        Assert.IsTrue(ExpectedCsv.SameBits(0.0, model.StationTerm("9990001\0x")));
        Assert.IsTrue(ExpectedCsv.SameBits(0.0, model.StationTerm("\0")));
    }

    [TestMethod]
    public void AStationNumberWithALoneSurrogateHasNoStationTerm()
    {
        using var model = Model.Open(Fixtures.StationTermModel);

        // As for paths, a lone surrogate is encoded as U+FFFD, so no number has it. Without the
        // surrogate, the number would be "9990001", whose station term is 0.4.
        Assert.IsTrue(ExpectedCsv.SameBits(0.0, model.StationTerm("9990001\uD800")));
    }

    [TestMethod]
    public void ANullStationNumberThrows()
    {
        using var model = Model.Open(Fixtures.StationTermModel);

        Assert.ThrowsExactly<ArgumentNullException>(() => model.StationTerm(null!));
    }

    [TestMethod]
    public void StationTermAfterDisposeThrowsWhileACallHoldsTheHandle()
    {
        var model = Model.Open(Fixtures.StationTermModel);
        bool added = false;

        // A reference on the handle stands in for a call in flight: the handle stays open
        // after Dispose, so IsClosed is false.
        model.Handle.DangerousAddRef(ref added);
        try
        {
            model.Dispose();

            Assert.IsFalse(model.Handle.IsClosed);
            Assert.ThrowsExactly<ObjectDisposedException>(() => model.StationTerm("9990001"));
            Assert.ThrowsExactly<ObjectDisposedException>(() => model.StationTerm(null!));
            Assert.ThrowsExactly<ObjectDisposedException>(() => model.StationTerm("9990001\0x"));
        }
        finally
        {
            model.Handle.DangerousRelease();
        }
    }

    [TestMethod]
    public void DisposeDuringPredictionsIsSafe()
    {
        var call = Fixtures.Calls()[0];
        var hypocenter = CallInputs.HypocenterOf(call);
        var sites = CallInputs.SitesOf(call.Rows);
        var model = Model.Open("model.bin");
        int completed = 0;

        Task<string?>[] workers = Enumerable.Range(0, 4).Select(_ => Task.Run(() =>
        {
            try
            {
                while (true)
                {
                    var results = model.Predict(hypocenter, sites, call.Offset);
                    string? mismatch = ExpectedCsv.FirstMismatch(0, call.Rows, results);
                    if (mismatch is not null)
                    {
                        return mismatch;
                    }
                    Interlocked.Increment(ref completed);
                }
            }
            catch (ObjectDisposedException)
            {
                return null;
            }
        })).ToArray();

        bool started = SpinWait.SpinUntil(
            () => Volatile.Read(ref completed) > 0, TimeSpan.FromSeconds(30));
        Assert.IsTrue(started, "no prediction completed before Dispose");
        model.Dispose();
        bool finished = Task.WaitAll(workers, TimeSpan.FromSeconds(30));

        Assert.IsTrue(finished, "the workers did not end after Dispose");
        Assert.IsGreaterThan(0, completed);
        foreach (var worker in workers)
        {
            Assert.IsNull(worker.Result);
        }
    }
}
