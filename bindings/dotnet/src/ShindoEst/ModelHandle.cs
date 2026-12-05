// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

using Microsoft.Win32.SafeHandles;

namespace ShindoEst;

/// <summary>
/// An open <c>shindo_est_model</c>. The marshaller counts references while a call uses it, so
/// the model is not closed during a call.
/// </summary>
internal sealed class ModelHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public ModelHandle()
        : base(ownsHandle: true)
    {
    }

    protected override bool ReleaseHandle()
    {
        Native.ModelClose(handle);
        return true;
    }
}
