// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System;
using System.Runtime.InteropServices;
using System.Threading;

namespace ShindoEst;

/// <summary>
/// A model that predicts JMA intensity. Any number of threads may call <see cref="Predict"/> and
/// <see cref="StationTerm"/> at once, and <see cref="Dispose"/> may run beside them: the native
/// model stays open until running calls finish.
/// </summary>
public sealed class Model : IDisposable
{
    private readonly ModelHandle _handle;
    private int _disposed;

    private Model(ModelHandle handle)
    {
        _handle = handle;
        ModelId = Marshal.PtrToStringUTF8(Native.ModelId(handle))!;
        Manifest = Marshal.PtrToStringUTF8(Native.ModelManifest(handle))!;
    }

    /// <summary>The model ID, copied when the model was opened.</summary>
    public string ModelId { get; }

    /// <summary>
    /// The manifest in its canonical text form, copied when the model was opened.
    /// </summary>
    public string Manifest { get; }

    internal ModelHandle Handle => _handle;

    /// <summary>Opens the model file at <paramref name="path"/>.</summary>
    /// <param name="path">The path of the model file.</param>
    /// <returns>The open model, which the caller must dispose.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="path"/> is null.</exception>
    /// <exception cref="ArgumentException">
    /// The path contains a NUL character or is not valid.
    /// </exception>
    /// <exception cref="System.IO.IOException">The file cannot be read.</exception>
    /// <exception cref="ModelFileException">The file is not a model file.</exception>
    /// <exception cref="IncompatibleLibraryException">
    /// The native library has an unsupported ABI version.
    /// </exception>
    /// <exception cref="ShindoEstException">
    /// The native library returned an error code with no dedicated exception type: 1 to 6, which
    /// calls made by this binding should never result in, 99 for a panic in the library, or a code
    /// this binding does not recognize.
    /// </exception>
    public static Model Open(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        if (path.Contains('\0'))
        {
            throw new ArgumentException("The path contains a NUL character.", nameof(path));
        }
        Library.EnsureCompatible();
        int code = Native.ModelOpenFile(path, out ModelHandle handle);
        if (code != 0)
        {
            handle.Dispose();
            Errors.ThrowIfError(code, path);
        }
        return new Model(handle);
    }

    /// <summary>Opens a model from the bytes of a model file.</summary>
    /// <param name="data">
    /// The bytes of the model file. The model keeps no reference to them.
    /// </param>
    /// <returns>The open model, which the caller must dispose.</returns>
    /// <exception cref="ModelFileException">The bytes are not a model file.</exception>
    /// <exception cref="IncompatibleLibraryException">
    /// The native library has an unsupported ABI version.
    /// </exception>
    /// <exception cref="ShindoEstException">
    /// The native library returned an error code with no dedicated exception type: 1 to 6, which
    /// calls made by this binding should never result in, 99 for a panic in the library, or a code
    /// this binding does not recognize.
    /// </exception>
    public static unsafe Model FromBytes(ReadOnlySpan<byte> data)
    {
        Library.EnsureCompatible();
        ModelHandle handle;
        int code;
        fixed (byte* bytes = data)
        {
            code = Native.ModelOpen(bytes, (nuint)data.Length, out handle);
        }
        if (code != 0)
        {
            handle.Dispose();
            Errors.ThrowIfError(code);
        }
        return new Model(handle);
    }

    /// <summary>Predicts the intensity at each site for one hypocenter.</summary>
    /// <param name="hypocenter">The earthquake source.</param>
    /// <param name="sites">The places to predict, which may be empty.</param>
    /// <param name="offset">Amount added to the instrumental intensity.</param>
    /// <param name="maxThreads">
    /// The largest number of threads to use, or 0 for the number of logical CPUs.
    /// </param>
    /// <returns>One result per site, in the order of <paramref name="sites"/>.</returns>
    /// <exception cref="ObjectDisposedException">The model is disposed.</exception>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="maxThreads"/> is negative.
    /// </exception>
    /// <exception cref="InputException">The hypocenter or the offset is invalid.</exception>
    /// <exception cref="ShindoEstException">
    /// The native library returned an error code with no dedicated exception type: 1 to 6, which
    /// calls made by this binding should never result in, 99 for a panic in the library, or a code
    /// this binding does not recognize.
    /// </exception>
    public unsafe SiteResult[] Predict(
        Hypocenter hypocenter, ReadOnlySpan<Site> sites, double offset = 0.0, int maxThreads = 0)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentOutOfRangeException.ThrowIfNegative(maxThreads);
        var options = new Native.Options
        {
            Size = (ulong)sizeof(Native.Options),
            Offset = offset,
            MaxThreads = (uint)maxThreads,
        };
        var results = new SiteResult[sites.Length];
        int code;
        // With no sites, both pointers are NULL, which the library accepts with a count of 0;
        // it still checks the hypocenter and the offset.
        fixed (Site* sitePointer = sites)
        fixed (SiteResult* resultPointer = results)
        {
            code = Native.Predict(
                _handle, &hypocenter, sitePointer, (nuint)sites.Length, &options, resultPointer);
        }
        Errors.ThrowIfError(code);
        return results;
    }

    /// <summary>
    /// Looks up the station term of the station with exactly the number
    /// <paramref name="number"/>, to give as <see cref="Site.StationTerm"/>.
    /// </summary>
    /// <param name="number">
    /// The station number. It is encoded as UTF-8 like the path of <see cref="Open"/>, so a lone
    /// surrogate becomes U+FFFD.
    /// </param>
    /// <returns>
    /// The station term, or 0 if the model file has no table or the number is not in it, as with
    /// an empty number or one that contains a NUL character.
    /// </returns>
    /// <exception cref="ObjectDisposedException">The model is disposed.</exception>
    /// <exception cref="ArgumentNullException"><paramref name="number"/> is null.</exception>
    /// <exception cref="ArgumentException">
    /// The native library reported that the station number is not valid UTF-8, which the encoding
    /// this binding uses should never result in.
    /// </exception>
    /// <exception cref="ShindoEstException">
    /// The native library returned an error code with no dedicated exception type: 1 or 2, which
    /// calls made by this binding should never result in, 99 for a panic in the library, or a code
    /// this binding does not recognize.
    /// </exception>
    public double StationTerm(string number)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(number);
        // The library reads the number up to the first NUL, so it would give the station term of
        // the part before it.
        if (number.Contains('\0'))
        {
            return 0.0;
        }
        int code = Native.ModelStationTerm(_handle, number, out double term);
        Errors.ThrowIfError(code);
        return term;
    }

    /// <summary>Closes the model. It may be called more than once.</summary>
    public void Dispose()
    {
        Interlocked.Exchange(ref _disposed, 1);
        _handle.Dispose();
    }
}
