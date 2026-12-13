// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {createHash} from 'node:crypto';
import {existsSync} from 'node:fs';
import {
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rm,
  writeFile,
} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {
  fetchRelease,
  fetchReleaseFile,
  parseReleaseSpec,
} from './fetch-release.js';

/**
 * Returns the SHA-256 of bytes as lower-case hexadecimal.
 * @param {string} bytes
 * @return {string}
 */
function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

const BYTES = Object.freeze({
  'index.json': '{"format": "shindo-est-data-1"}',
  'model.bin': 'model bytes',
  'code_p.dat': 'stations',
});

/**
 * Returns a copy of an object without one key.
 * @param {!Object<string, string>} object
 * @param {string} key
 * @return {!Object<string, string>}
 */
function without(object, key) {
  return Object.fromEntries(
    Object.entries(object).filter(([name]) => name !== key),
  );
}

const SPEC = Object.freeze({
  repository: 'oruponu/shindo-est',
  tag: 'model/test-1',
  files: Object.freeze(
    Object.fromEntries(
      Object.entries(BYTES).map(([name, bytes]) => [name, sha256(bytes)]),
    ),
  ),
});

/**
 * Returns a fetcher that serves the bytes by the last part of the URL, and
 * the URLs it was asked for.
 * @param {!Object<string, string>} bytes
 * @return {{fetcher: function(string): !Promise<!Response>,
 *     urls: !Array<string>}}
 */
function fakeFetcher(bytes) {
  const /** !Array<string> */ urls = [];
  const fetcher = async url => {
    urls.push(url);
    const name = url.slice(url.lastIndexOf('/') + 1);
    return name in bytes
      ? new Response(bytes[name])
      : new Response('Not Found', {status: 404});
  };
  return {fetcher, urls};
}

describe('parseReleaseSpec', () => {
  it('parses a release spec', () => {
    expect(parseReleaseSpec(JSON.stringify(SPEC))).toEqual(SPEC);
  });

  it.each(['a/b.bin', '../model.bin', 'a\\b', 'c:model.bin', '..', '.'])(
    'refuses the file name %j',
    name => {
      const files = {...SPEC.files, [name]: sha256('x')};
      expect(() => parseReleaseSpec(JSON.stringify({...SPEC, files}))).toThrow(
        /name/,
      );
    },
  );

  it.each(['abc', 'A'.repeat(64), '0'.repeat(63), 1])(
    'refuses the SHA-256 %j',
    digest => {
      const files = {...SPEC.files, 'model.bin': digest};
      expect(() => parseReleaseSpec(JSON.stringify({...SPEC, files}))).toThrow(
        /SHA-256/,
      );
    },
  );

  it('refuses a spec without index.json', () => {
    const files = without(SPEC.files, 'index.json');
    expect(() => parseReleaseSpec(JSON.stringify({...SPEC, files}))).toThrow(
      /index\.json/,
    );
  });

  it('refuses a repository or tag that is not a plain name', () => {
    for (const repository of ['shindo-est', 'a/b/c', '../x', 'https://x/y']) {
      expect(() =>
        parseReleaseSpec(JSON.stringify({...SPEC, repository})),
      ).toThrow(/repository/);
    }
    for (const tag of ['', '../x', 'a b', 'a?b']) {
      expect(() => parseReleaseSpec(JSON.stringify({...SPEC, tag}))).toThrow(
        /tag/,
      );
    }
  });
});

describe('fetchRelease', () => {
  let root = '';
  let out = '';

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), 'fetch-release-'));
    out = join(root, 'public', 'data');
  });

  afterEach(async () => {
    await rm(root, {recursive: true, force: true});
  });

  it('writes the files when every SHA-256 matches', async () => {
    const {fetcher, urls} = fakeFetcher(BYTES);
    await fetchRelease(SPEC, out, fetcher);
    for (const [name, bytes] of Object.entries(BYTES)) {
      expect(await readFile(join(out, name), 'utf8')).toBe(bytes);
    }
    expect(urls.sort()).toEqual(
      Object.keys(BYTES)
        .map(
          name =>
            'https://github.com/oruponu/shindo-est/releases/download/' +
            `model/test-1/${name}`,
        )
        .sort(),
    );
  });

  it('replaces what the directory held before', async () => {
    await mkdir(out, {recursive: true});
    await writeFile(join(out, 'old.json'), 'old');
    await fetchRelease(SPEC, out, fakeFetcher(BYTES).fetcher);
    expect((await readdir(out)).sort()).toEqual(Object.keys(BYTES).sort());
  });

  it('writes nothing when one SHA-256 differs', async () => {
    await mkdir(out, {recursive: true});
    await writeFile(join(out, 'old.json'), 'old');
    const bytes = {...BYTES, 'model.bin': 'other bytes'};
    await expect(
      fetchRelease(SPEC, out, fakeFetcher(bytes).fetcher),
    ).rejects.toThrow(/model\.bin/);
    expect(existsSync(out)).toBe(false);
    expect(await readdir(join(root, 'public'))).toEqual([]);
  });

  it('fails on a missing asset (404)', async () => {
    await mkdir(out, {recursive: true});
    await writeFile(join(out, 'old.json'), 'old');
    const bytes = without(BYTES, 'code_p.dat');
    await expect(
      fetchRelease(SPEC, out, fakeFetcher(bytes).fetcher),
    ).rejects.toThrow(/code_p\.dat.*404/);
    expect(existsSync(out)).toBe(false);
    expect(await readdir(join(root, 'public'))).toEqual([]);
  });

  it('removes what the directory held when a fetch throws', async () => {
    await mkdir(out, {recursive: true});
    await writeFile(join(out, 'old.json'), 'old');
    const fetcher = async () => {
      throw new Error('offline');
    };
    await expect(fetchRelease(SPEC, out, fetcher)).rejects.toThrow(/offline/);
    expect(await readdir(join(root, 'public'))).toEqual([]);
  });

  it('refuses a file name with a slash before fetching', async () => {
    const {fetcher, urls} = fakeFetcher(BYTES);
    const spec = {...SPEC, files: {...SPEC.files, 'a/b.bin': sha256('x')}};
    await expect(fetchRelease(spec, out, fetcher)).rejects.toThrow(/name/);
    expect(urls).toEqual([]);
  });

  it('removes what the directory held when the spec is not valid', async () => {
    await mkdir(out, {recursive: true});
    await writeFile(join(out, 'old.json'), 'old');
    const {fetcher, urls} = fakeFetcher(BYTES);
    const spec = {...SPEC, files: {}};
    await expect(fetchRelease(spec, out, fetcher)).rejects.toThrow(
      /index\.json/,
    );
    expect(urls).toEqual([]);
    expect(existsSync(out)).toBe(false);
  });
});

describe('fetchReleaseFile', () => {
  let root = '';
  let out = '';
  let specPath = '';

  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), 'fetch-release-'));
    out = join(root, 'public', 'data');
    specPath = join(root, 'release.json');
    await mkdir(out, {recursive: true});
    await writeFile(join(out, 'old.json'), 'old');
  });

  afterEach(async () => {
    await rm(root, {recursive: true, force: true});
  });

  it('fetches the release that the file names', async () => {
    await writeFile(specPath, JSON.stringify(SPEC));
    const spec = await fetchReleaseFile(
      specPath,
      out,
      fakeFetcher(BYTES).fetcher,
    );
    expect(spec).toEqual(SPEC);
    expect((await readdir(out)).sort()).toEqual(Object.keys(BYTES).sort());
  });

  it.each([
    ['lists no files', JSON.stringify({...SPEC, files: {}})],
    ['is not JSON', '{"repository": '],
    ['is missing', null],
  ])(
    'removes what the directory held when the file %s',
    async (description, text) => {
      if (text !== null) {
        await writeFile(specPath, text);
      }
      const {fetcher, urls} = fakeFetcher(BYTES);
      await expect(fetchReleaseFile(specPath, out, fetcher)).rejects.toThrow();
      expect(urls).toEqual([]);
      expect(existsSync(out)).toBe(false);
    },
  );

  it('warns when it cannot remove the directory', async () => {
    await writeFile(specPath, JSON.stringify({...SPEC, files: {}}));
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    try {
      // No file operation accepts a path with a NUL character in it.
      await expect(
        fetchReleaseFile(specPath, `${out}\0`, fakeFetcher(BYTES).fetcher),
      ).rejects.toThrow(/index\.json/);
      expect(warn).toHaveBeenCalledOnce();
      expect(warn.mock.calls[0][0]).toMatch(/could not remove .*data/);
    } finally {
      warn.mockRestore();
    }
  });
});
