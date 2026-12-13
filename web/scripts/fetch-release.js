// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Fetches the data files of the GitHub Release that
 * web/release.json names, checks their SHA-256, and puts them in
 * web/public/data, which the build copies into dist/data.
 */

import {createHash} from 'node:crypto';
import {
  mkdir,
  mkdtemp,
  readFile,
  rename,
  rm,
  writeFile,
} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const WEB = fileURLToPath(new URL('..', import.meta.url));
const SPEC_PATH = join(WEB, 'release.json');
const OUT_DIRECTORY = join(WEB, 'public', 'data');
// The same rule as the data index of the page (src/hosted.ts): a file name
// with no directory, drive, or scheme.
const FILE_NAME = /^[A-Za-z0-9._-]+$/;
const REPOSITORY = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
// A tag may have slashes, as in model/<model ID>, but no part may be . or ..
const TAG = /^[A-Za-z0-9._-]+(\/[A-Za-z0-9._-]+)*$/;
const SHA256 = /^[0-9a-f]{64}$/;
const INDEX = 'index.json';

/**
 * A release and the SHA-256 of each file to fetch from it.
 * @typedef {{
 *   repository: string,
 *   tag: string,
 *   files: !Object<string, string>
 * }} ReleaseSpec
 */

/**
 * Reads a release spec.
 * @param {string} text
 * @return {!ReleaseSpec}
 * @throws {!Error} The text is not a valid spec. The message names the value
 *     that is wrong.
 */
export function parseReleaseSpec(text) {
  return checkSpec(JSON.parse(text));
}

/**
 * Checks a release spec and returns a copy that holds only its repository,
 * tag, and files.
 * @param {*} value
 * @return {!ReleaseSpec}
 * @throws {!Error} The value is not a valid spec.
 */
function checkSpec(value) {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error('the release spec is not an object');
  }
  const {repository, tag, files} = value;
  if (!isPath(repository, REPOSITORY)) {
    throw new Error(`the repository ${repository} is not owner/name`);
  }
  if (!isPath(tag, TAG)) {
    throw new Error(`the tag ${tag} is not a plain tag name`);
  }
  if (typeof files !== 'object' || files === null || Array.isArray(files)) {
    throw new Error('files is not an object');
  }
  for (const [name, digest] of Object.entries(files)) {
    if (!FILE_NAME.test(name) || name === '.' || name === '..') {
      throw new Error(`${name} is not the name of a file in the directory`);
    }
    if (typeof digest !== 'string' || !SHA256.test(digest)) {
      throw new Error(`the SHA-256 of ${name} is not 64 lower-case hex digits`);
    }
  }
  if (!(INDEX in files)) {
    throw new Error(`files does not list ${INDEX}`);
  }
  return {repository, tag, files: {...files}};
}

/**
 * Tells whether a value is text that matches a pattern of names joined by
 * slashes, none of which is . or .., so that it stays inside the URL path.
 * @param {*} value
 * @param {!RegExp} pattern
 * @return {boolean}
 */
function isPath(value, pattern) {
  return (
    typeof value === 'string' &&
    pattern.test(value) &&
    value.split('/').every(part => part !== '.' && part !== '..')
  );
}

/**
 * Fetches every file of a release and puts them in a directory, replacing
 * what it held, only if the spec is valid and each SHA-256 matches.
 * Otherwise the directory is removed, so that no file from an earlier fetch
 * is left to be served.
 * @param {!ReleaseSpec} spec
 * @param {string} outDirectory
 * @param {function(string): !Promise<!Response>=} fetcher
 * @return {!Promise<void>}
 */
export async function fetchRelease(spec, outDirectory, fetcher = fetch) {
  let staging = '';
  try {
    const {repository, tag, files} = checkSpec(spec);
    const parent = dirname(outDirectory);
    await mkdir(parent, {recursive: true});
    // A directory next to the output, so that renaming it does not cross file
    // systems.
    staging = await mkdtemp(join(parent, '.fetch-release-'));
    for (const [name, expected] of Object.entries(files)) {
      const url =
        `https://github.com/${repository}/releases/download/` +
        `${tag.split('/').map(encodeURIComponent).join('/')}/${name}`;
      const response = await fetcher(url);
      if (!response.ok) {
        throw new Error(`${name}: the server answered ${response.status}`);
      }
      const bytes = Buffer.from(await response.arrayBuffer());
      const actual = createHash('sha256').update(bytes).digest('hex');
      if (actual !== expected) {
        throw new Error(`${name}: the SHA-256 is ${actual}, not ${expected}`);
      }
      // Where case is ignored, as on Windows, a name that differs from an
      // earlier one only in case fails here instead of replacing its file.
      await writeFile(join(staging, name), bytes, {flag: 'wx'});
    }
    await rm(outDirectory, {recursive: true, force: true});
    await rename(staging, outDirectory);
  } catch (error) {
    await removeAll([staging, outDirectory].filter(path => path !== ''));
    throw error;
  }
}

/**
 * Reads a release spec from a file and fetches the release into a
 * directory, as fetchRelease does. If the file cannot be read or is not a
 * valid spec, the directory is removed too.
 * @param {string} specPath
 * @param {string} outDirectory
 * @param {function(string): !Promise<!Response>=} fetcher
 * @return {!Promise<!ReleaseSpec>} The spec of the release fetched.
 */
export async function fetchReleaseFile(
  specPath,
  outDirectory,
  fetcher = fetch,
) {
  let spec;
  try {
    spec = parseReleaseSpec(await readFile(specPath, 'utf8'));
  } catch (error) {
    await removeAll([outDirectory]);
    throw error;
  }
  await fetchRelease(spec, outDirectory, fetcher);
  return spec;
}

/**
 * Removes files and directories. Each one is tried even if another fails. A
 * failure is printed as a warning, not thrown, so that the error reported is
 * the one that stopped the fetch.
 * @param {!Array<string>} paths
 * @return {!Promise<void>}
 */
async function removeAll(paths) {
  const results = await Promise.allSettled(
    paths.map(path => rm(path, {recursive: true, force: true})),
  );
  results.forEach((result, i) => {
    if (result.status === 'rejected') {
      console.warn(
        `fetch-release: could not remove ${paths[i]}: ` +
          `${result.reason?.message ?? result.reason}`,
      );
    }
  });
}

/**
 * Fetches the release that release.json names into public/data.
 * @return {!Promise<void>}
 */
async function main() {
  const spec = await fetchReleaseFile(SPEC_PATH, OUT_DIRECTORY);
  console.log(
    `Fetched ${Object.keys(spec.files).length} files of ${spec.tag} ` +
      `into ${OUT_DIRECTORY}`,
  );
}

if (resolve(process.argv[1] ?? '') === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(`fetch-release: ${error.message}`);
    process.exit(1);
  });
}
