// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Builds crates/shindo-est-wasm and writes its JavaScript
 * bindings to web/src/wasm, after checking that the wasm-bindgen CLI has the
 * version of the wasm-bindgen crate in Cargo.lock.
 */

import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

const ROOT = fileURLToPath(new URL('../..', import.meta.url));
const TARGET = 'wasm32-unknown-unknown';
const WASM_BINDGEN_PACKAGE =
  /\[\[package\]\]\r?\nname = "wasm-bindgen"\r?\nversion = "([^"]+)"/;

/**
 * Returns the version of the wasm-bindgen crate in Cargo.lock.
 * @return {string}
 */
function lockedVersion() {
  const lock = readFileSync(join(ROOT, 'Cargo.lock'), 'utf8');
  const match = WASM_BINDGEN_PACKAGE.exec(lock);
  if (match === null) {
    throw new Error('Cargo.lock has no wasm-bindgen package');
  }
  return match[1];
}

/**
 * Returns the version of the wasm-bindgen CLI, or null if it is missing.
 * @return {?string}
 */
function cliVersion() {
  try {
    const output = execFileSync('wasm-bindgen', ['--version'], {
      encoding: 'utf8',
    });
    return output.trim().split(/\s+/)[1] ?? null;
  } catch {
    return null;
  }
}

/**
 * Builds the crate with Cargo.lock as it is and returns the path of the
 * .wasm file that Cargo reports, wherever the target directory is.
 * @return {string}
 */
function buildWasm() {
  const output = execFileSync(
    'cargo',
    [
      'build',
      '-p',
      'shindo-est-wasm',
      '--release',
      '--locked',
      '--target',
      TARGET,
      '--message-format=json-render-diagnostics',
    ],
    {cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit']},
  );
  for (const line of output.split('\n')) {
    if (!line.startsWith('{')) {
      continue;
    }
    const message = JSON.parse(line);
    if (
      message.reason === 'compiler-artifact' &&
      message.target.name === 'shindo_est_wasm'
    ) {
      const wasm = message.filenames.find(name => name.endsWith('.wasm'));
      if (wasm !== undefined) {
        return wasm;
      }
    }
  }
  throw new Error('cargo reported no .wasm file for shindo-est-wasm');
}

/**
 * Checks the CLI version, builds the crate, and writes the bindings.
 */
function main() {
  const required = lockedVersion();
  const found = cliVersion();
  if (found !== required) {
    console.error(
      `wasm-bindgen-cli ${required} is required (found ${found ?? 'none'}): ` +
        `cargo install wasm-bindgen-cli --version ${required}`,
    );
    process.exit(1);
  }
  const wasm = buildWasm();
  execFileSync(
    'wasm-bindgen',
    [
      '--target',
      'web',
      '--out-dir',
      join(ROOT, 'web', 'src', 'wasm'),
      '--out-name',
      'shindo_est',
      wasm,
    ],
    {cwd: ROOT, stdio: 'inherit'},
  );
}

main();
