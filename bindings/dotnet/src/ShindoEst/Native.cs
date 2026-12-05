// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace ShindoEst;

/// <summary>
/// Imports of the C ABI in shindo_est.h. Strings the library returns are static or owned by a
/// handle, so they come back as pointers: a string return value would make the marshaller free
/// them.
/// </summary>
internal static unsafe partial class Native
{
    private const string LibraryName = "shindo_est_ffi";

    [LibraryImport(LibraryName, EntryPoint = "shindo_est_error_message")]
    internal static partial nint ErrorMessage(int code);

    [LibraryImport(LibraryName, EntryPoint = "shindo_est_abi_version")]
    internal static partial uint AbiVersion();

    [LibraryImport(LibraryName, EntryPoint = "shindo_est_version")]
    internal static partial nint Version();

    [LibraryImport(LibraryName, EntryPoint = "shindo_est_intensity_class")]
    internal static partial int IntensityClass(double instrumental);

    [LibraryImport(LibraryName, EntryPoint = "shindo_est_intensity_label")]
    internal static partial nint IntensityLabel(int intensityClass);
}
