// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Reads the ARV table that training.arv writes.
 */

/** The header line of the table. */
export const ARV_HEADER = 'number,arv';
const COLUMNS = 2;
// A decimal number as Python's repr() of a float writes it, such as 1.25 or
// 1e-05, so that forms such as 0x10 that Number() also reads are refused.
const DECIMAL = /^\d+(\.\d+)?(e[-+]?\d+)?$/;

/**
 * Reads the ARV of each station.
 * @param text The table as text: a header line and one line per station with
 *     the number and the ARV.
 * @return The ARV of each station number.
 * @throws {Error} The header differs, or a line does not hold a new station
 *     and two columns, or the ARV is not a positive number. The message names
 *     the line.
 */
export function parseArvTable(text: string): Map<string, number> {
  const lines = text.split('\n').map(line => line.replace(/\r$/, ''));
  if (lines[0] !== ARV_HEADER) {
    throw new Error(`the header is not ${ARV_HEADER}`);
  }
  const table = new Map<string, number>();
  const seen = new Set<string>();
  lines.slice(1).forEach((line, index) => {
    if (line === '') {
      return;
    }
    const lineNumber = index + 2;
    const columns = line.split(',');
    if (columns.length !== COLUMNS || seen.has(columns[0])) {
      throw new Error(`line ${lineNumber}: not a new station and an ARV`);
    }
    seen.add(columns[0]);
    const value = DECIMAL.test(columns[1]) ? Number(columns[1]) : NaN;
    if (!Number.isFinite(value) || value <= 0) {
      throw new Error(
        `line ${lineNumber}: ${columns[1]} is not a positive ARV`,
      );
    }
    table.set(columns[0], value);
  });
  return table;
}
