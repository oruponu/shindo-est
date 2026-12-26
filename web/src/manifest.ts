// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads values from the manifest of a model, as
 * docs/model-format.md describes it.
 */

const BYTE_ORDER_MARK = 0xfeff;
// The start of an arv_source that marks models trained without the ARV.
const NO_ARV_SOURCE = 'none';

/**
 * Returns the value of a key in a manifest.
 * @param manifest The manifest: key=value lines, with empty lines, a leading
 *     byte order mark, and CR LF line endings accepted.
 * @param key The key, which should appear at most once.
 * @return The value of the first line with the key, or null if none has it.
 */
export function manifestValue(manifest: string, key: string): string | null {
  const text =
    manifest.charCodeAt(0) === BYTE_ORDER_MARK ? manifest.slice(1) : manifest;
  for (const rawLine of text.split('\n')) {
    const line = rawLine.replace(/\r$/, '');
    const equals = line.indexOf('=');
    if (equals !== -1 && line.slice(0, equals) === key) {
      return line.slice(equals + 1);
    }
  }
  return null;
}

/**
 * Tells whether a model needs the ARV of each site: false when it takes the
 * station term instead, and otherwise only when its arv_source starts with
 * none, which marks models trained with an ARV of 1.0 at every site.
 * @param model The model's manifest and whether it takes the station term.
 */
export function modelUsesArv(model: {
  manifest: string;
  usesStationTerm: boolean;
}): boolean {
  if (model.usesStationTerm) {
    return false;
  }
  const source = manifestValue(model.manifest, 'arv_source');
  return source === null || !source.startsWith(NO_ARV_SOURCE);
}
