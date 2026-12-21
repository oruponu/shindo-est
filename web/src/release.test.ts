// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Checks that the released model predicts what was recorded for
 * the quakes served with the page, so that a change to the library that
 * should not change a prediction is caught.
 */

import {createHash} from 'node:crypto';
import {existsSync, readFileSync, writeFileSync} from 'node:fs';
import {beforeAll, describe, expect, it} from 'vitest';

import {parseDataIndex} from './hosted';
import {Quake, parseQuake} from './quake';
import {quakeSites, uniformArv} from './sites';
import {Station, parseStationList} from './stations';
import {Model, initSync} from './wasm/shindo_est';

const DATA = new URL('../public/data/', import.meta.url);
const DIGESTS = new URL('../fixtures/release-digests.json', import.meta.url);
const TIMEOUT_MS = 120_000;
const JSON_INDENT = 2;
// Without the data a local run skips the check; CI and a run that writes the
// digests must not.
const WRITING = process.env.SHINDO_EST_WRITE_DIGESTS === '1';
const REQUIRED = process.env.CI !== undefined || WRITING;
const MODEL = new URL('model.bin', DATA);
const RELEASE = new URL('../release.json', import.meta.url);
const HAS_DATA = existsSync(MODEL);

interface QuakeDigest {
  siteCount: number;
  /** The SHA-256 of the result arrays, as hexadecimal. */
  sha256: string;
}

/** The contents of release-digests.json. */
interface Digests {
  /** The SHA-256 of model.bin, as hexadecimal. */
  model: string;
  /** What is recorded for each quake, by quake ID. */
  quakes: Record<string, QuakeDigest>;
}

/** Returns the SHA-256 of the chunks joined, as hexadecimal. */
function sha256(...chunks: Uint8Array[]): string {
  const hash = createHash('sha256');
  for (const chunk of chunks) {
    hash.update(chunk);
  }
  return hash.digest('hex');
}

/** Returns the bytes of an array, without copying them. */
function bytesOf(array: Int32Array | Float64Array): Uint8Array {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

function readDigests(): Digests {
  return JSON.parse(readFileSync(DIGESTS, 'utf8')) as Digests;
}

/** Returns the SHA-256 of each released data file, by file name. */
function releasedFiles(): Record<string, string> {
  const release = JSON.parse(readFileSync(RELEASE, 'utf8')) as {
    files: Record<string, string>;
  };
  return release.files;
}

/** Throws an Error if a data file is missing or is not the released one. */
function checkData(files: Record<string, string>): void {
  for (const [name, digest] of Object.entries(files)) {
    const file = new URL(name, DATA);
    if (!existsSync(file) || sha256(readFileSync(file)) !== digest) {
      throw new Error(
        `web/public/data/${name} is missing or is not the released file: ` +
          'run npm run fetch-release',
      );
    }
  }
}

/** Predicts a quake at its sites and returns what is recorded for it. */
function digestQuake(
  model: Model,
  stations: Station[],
  arv: ReadonlyMap<string, number>,
  quake: Quake,
): QuakeDigest {
  const sites = quakeSites(stations, arv, quake);
  const hypocenter = quake.hypocenter;
  const prediction = model.predict(
    hypocenter.latitude,
    hypocenter.longitude,
    hypocenter.depth,
    hypocenter.magnitude,
    sites.latitude,
    sites.longitude,
    sites.arv,
    /* offset= */ 0,
  );
  try {
    // Status 0 everywhere means no NaN, whose bit pattern can vary, so the
    // digest depends only on the values.
    expect(
      prediction.status.some(status => status !== 0),
      `quake ${quake.id} has a site without a prediction`,
    ).toBe(false);
    return {
      siteCount: sites.stations.length,
      sha256: sha256(
        bytesOf(prediction.status),
        bytesOf(prediction.intensityClass),
        bytesOf(prediction.instrumental),
        bytesOf(prediction.probability),
        bytesOf(prediction.regression),
      ),
    };
  } finally {
    prediction.free();
  }
}

describe.skipIf(!HAS_DATA && !REQUIRED)('the released model', () => {
  let computed: Digests;

  beforeAll(() => {
    initSync({
      module: readFileSync(
        new URL('./wasm/shindo_est_bg.wasm', import.meta.url),
      ),
    });
    const files = releasedFiles();
    checkData(files);
    const modelDigest = files['model.bin'];
    if (!WRITING && readDigests().model !== modelDigest) {
      throw new Error(
        'release-digests.json was recorded with another model: regenerate ' +
          'it as web/fixtures/README.md describes',
      );
    }
    const model = Model.fromBytes(readFileSync(MODEL));
    const index = parseDataIndex(
      readFileSync(new URL('index.json', DATA), 'utf8'),
    );
    const stations = parseStationList(
      readFileSync(new URL(index.stations, DATA), 'utf8'),
    );
    const arv = uniformArv(stations);
    const quakes: Record<string, QuakeDigest> = {};
    for (const name of index.quakes) {
      const quake = parseQuake(readFileSync(new URL(name, DATA), 'utf8'));
      quakes[quake.id] = digestQuake(model, stations, arv, quake);
    }
    computed = {model: modelDigest, quakes};
    if (WRITING) {
      writeFileSync(
        DIGESTS,
        JSON.stringify(computed, null, JSON_INDENT) + '\n',
      );
    }
  }, TIMEOUT_MS);

  it('predicts as recorded', () => {
    const recorded = readDigests();
    expect(Object.keys(computed.quakes).sort()).toEqual(
      Object.keys(recorded.quakes).sort(),
    );
    const differing = Object.keys(recorded.quakes).filter(
      id =>
        computed.quakes[id].siteCount !== recorded.quakes[id].siteCount ||
        computed.quakes[id].sha256 !== recorded.quakes[id].sha256,
    );
    expect(differing, 'quakes whose predictions differ').toEqual([]);
  });
});
