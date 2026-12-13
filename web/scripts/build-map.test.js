// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Tests for build-map.js on small shapefiles written by
 * mapshaper, with failures injected into the file system calls.
 */

import {createHash} from 'node:crypto';
import {
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rm,
  writeFile,
} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {basename, dirname, isAbsolute, join, relative} from 'node:path';
import mapshaper from 'mapshaper';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {buildMap, findSource} from './build-map.js';

/**
 * Failures to inject into the file system calls of build-map.js, by the name
 * of the call: a list of tests of the path. A call whose path passes one of
 * them fails, and that test is removed, so each fails one call.
 * @type {!Map<string, !Array<function(string): boolean>>}
 */
const faults = vi.hoisted(() => new Map());

vi.mock('node:fs/promises', async importOriginal => {
  const actual = await importOriginal();
  const faulty =
    (name, call, index) =>
    async (...args) => {
      const tests = faults.get(name) ?? [];
      const failing = tests.findIndex(test => test(String(args[index])));
      if (failing >= 0) {
        tests.splice(failing, 1);
        throw new Error(`injected ${name} failure`);
      }
      return call(...args);
    };
  return {
    ...actual,
    rename: faulty('rename', actual.rename, 1),
    rm: faulty('rm', actual.rm, 0),
    writeFile: faulty('writeFile', actual.writeFile, 0),
  };
});

const AREAS_FOLDER = '20240520_AreaForecastLocalE_GIS';
const PREFECTURES_FOLDER = '20190125_AreaInformationPrefectureEarthquake_GIS';
const OUTPUTS = Object.freeze([
  'land.geojson',
  'borders.geojson',
  'sources.json',
  'NOTICE.txt',
]);
const EXPECTED = Object.freeze({areaFeatures: 5, areaCodes: 4, prefectures: 2});

/**
 * Returns a rectangle as a GeoJSON polygon.
 * @param {number} west
 * @param {number} south
 * @param {number} east
 * @param {number} north
 * @return {!Object}
 */
function box(west, south, east, north) {
  return {
    type: 'Polygon',
    coordinates: [
      [
        [west, south],
        [east, south],
        [east, north],
        [west, north],
        [west, south],
      ],
    ],
  };
}

// A name in Japanese, "chiiki" (area), as the sources have, which the output
// must not keep.
const NAME = '\u5730\u57df';

/**
 * Returns a feature collection of polygons, each with a code and a name.
 * @param {!Array<!Array<*>>} items Pairs of a code and a polygon.
 * @return {!Object}
 */
function collection(items) {
  return {
    type: 'FeatureCollection',
    features: items.map(([code, geometry]) => ({
      type: 'Feature',
      properties: {code, name: NAME},
      geometry,
    })),
  };
}

/**
 * Returns the prefectures: 01 and 02, side by side.
 * @return {!Object}
 */
function prefectures() {
  return collection([
    ['01', box(130, 33, 131, 34)],
    ['02', box(131, 33, 132, 34)],
  ]);
}

/**
 * Returns the areas: two parts of area 100 that touch, areas 101 and 200,
 * and a small island, area 201.
 * @param {!Object=} island The polygon of the island.
 * @return {!Object}
 */
function areas(island = box(131.9, 33.9, 131.903, 33.9031234)) {
  return collection([
    ['100', box(130, 33, 130.5, 33.5)],
    ['100', box(130, 33.5, 130.5, 34)],
    ['101', box(130.5, 33, 131, 34)],
    ['200', box(131, 33, 131.8, 34)],
    ['201', island],
  ]);
}

/**
 * Returns the total length of segments, in degrees.
 * @param {!Array<!Array<!Array<number>>>} lines
 * @return {number}
 */
function totalLength(lines) {
  return lines.reduce(
    (sum, [[x1, y1], [x2, y2]]) => sum + Math.hypot(x2 - x1, y2 - y1),
    0,
  );
}

/**
 * Returns the SHA-256 of bytes as lower-case hexadecimal.
 * @param {!Buffer} bytes
 * @return {string}
 */
function sha256(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

/**
 * Writes a feature collection as the .shp, .shx and .dbf of a shapefile.
 * @param {!Object} features
 * @param {string} directory
 * @param {string} name The file name without the extension.
 * @return {!Promise<void>}
 */
async function writeShapefile(features, directory, name) {
  const output = await mapshaper.applyCommands(
    '-i in.json -o format=shapefile out.shp',
    {'in.json': JSON.stringify(features)},
  );
  await mkdir(directory, {recursive: true});
  for (const extension of ['.shp', '.shx', '.dbf']) {
    await writeFile(
      join(directory, name + extension),
      output['out' + extension],
    );
  }
}

let root = '';
let source = '';
let out = '';

/**
 * Builds the map from the test sources into the test output.
 * @param {!Object=} options
 * @return {!Promise<!Object>}
 */
function build(options = {}) {
  return buildMap({
    sourceDirectory: source,
    outDirectory: out,
    expected: EXPECTED,
    log: () => {},
    ...options,
  });
}

/**
 * Reads a JSON file of the output.
 * @param {string} name
 * @return {!Promise<*>}
 */
async function readOutput(name) {
  return JSON.parse(await readFile(join(out, name), 'utf8'));
}

/**
 * Reads every output file as text.
 * @return {!Promise<!Object<string, string>>}
 */
async function readAll() {
  const /** !Object<string, string> */ files = {};
  for (const name of OUTPUTS) {
    files[name] = await readFile(join(out, name), 'utf8');
  }
  return files;
}

/**
 * Returns every position of the lines of one kind.
 * @param {!Object} borders
 * @param {string} kind
 * @return {!Array<!Array<number>>}
 */
function positions(borders, kind) {
  return borders.features
    .filter(feature => feature.properties.kind === kind)
    .flatMap(feature =>
      feature.geometry.type === 'LineString'
        ? feature.geometry.coordinates
        : feature.geometry.coordinates.flat(),
    );
}

/**
 * Returns every segment, as a pair of positions, of the lines of one kind.
 * @param {!Object} borders
 * @param {string} kind
 * @return {!Array<!Array<!Array<number>>>}
 */
function segments(borders, kind) {
  return borders.features
    .filter(feature => feature.properties.kind === kind)
    .flatMap(feature =>
      feature.geometry.type === 'LineString'
        ? [feature.geometry.coordinates]
        : feature.geometry.coordinates,
    )
    .flatMap(line => line.slice(1).map((end, i) => [line[i], end]));
}

beforeEach(async () => {
  root = await mkdtemp(join(tmpdir(), 'build-map-test-'));
  source = join(root, 'source');
  out = join(root, 'out');
  await writeShapefile(areas(), join(source, AREAS_FOLDER), 'a');
  await writeShapefile(prefectures(), join(source, PREFECTURES_FOLDER), 'p');
});

afterEach(async () => {
  faults.clear();
  await rm(root, {recursive: true, force: true});
});

describe('buildMap', () => {
  it('writes land with only the area code, one feature per code', async () => {
    await build();
    const land = await readOutput('land.geojson');
    expect(land.features.map(feature => feature.properties)).toEqual([
      {code: '100'},
      {code: '101'},
      {code: '200'},
      {code: '201'},
    ]);
  });

  it('splits the lines into area, prefecture and coast', async () => {
    await build();
    const borders = await readOutput('borders.geojson');
    const kinds = borders.features.map(feature => feature.properties.kind);
    expect([...new Set(kinds)]).toEqual(['area', 'prefecture', 'coast']);
    expect(kinds).toEqual(
      [...kinds].sort(
        (a, b) =>
          ['area', 'prefecture', 'coast'].indexOf(a) -
          ['area', 'prefecture', 'coast'].indexOf(b),
      ),
    );
    expect(positions(borders, 'area').every(([lng]) => lng === 130.5)).toBe(
      true,
    );
    expect(positions(borders, 'prefecture').every(([lng]) => lng === 131)).toBe(
      true,
    );
    for (const feature of borders.features) {
      expect(Object.keys(feature.properties)).toEqual(['kind']);
    }
  });

  it('keeps the borders between areas out of the coastline', async () => {
    await build();
    const borders = await readOutput('borders.geojson');
    const alongBorders = segments(borders, 'coast').filter(
      ([[west], [east]]) => west === east && (west === 130.5 || west === 131),
    );
    expect(alongBorders).toEqual([]);
    expect(positions(borders, 'coast').some(([lng]) => lng > 131.85)).toBe(
      true,
    );
  });

  it('draws each border once and in full', async () => {
    await build();
    const borders = await readOutput('borders.geojson');
    const all = ['area', 'prefecture', 'coast'].flatMap(kind =>
      segments(borders, kind),
    );
    const keys = all.map(segment => JSON.stringify([...segment].sort()));
    expect(new Set(keys).size).toBe(keys.length);
    expect(totalLength(segments(borders, 'area'))).toBeCloseTo(1, 9);
    expect(totalLength(segments(borders, 'prefecture'))).toBeCloseTo(1, 9);
    // The outline of the areas on the mainland, 1.8 by 1 degrees, as no area
    // covers 131.8 to 132: 1.8 * 2 + 1 * 2.
    const mainland = segments(borders, 'coast').filter(
      ([[x1], [x2]]) => x1 < 131.85 && x2 < 131.85,
    );
    expect(totalLength(mainland)).toBeCloseTo(5.6, 9);
  });

  it('draws no line between parts of the same area', async () => {
    await build();
    const borders = await readOutput('borders.geojson');
    const inner = [
      ...positions(borders, 'area'),
      ...positions(borders, 'prefecture'),
    ];
    expect(inner.length).toBeGreaterThan(0);
    expect(inner.some(([lng]) => lng < 130.5)).toBe(false);
  });

  it('keeps a small island under strong simplification', async () => {
    await build({interval: 5000});
    const land = await readOutput('land.geojson');
    const island = land.features.find(
      feature => feature.properties.code === '201',
    );
    expect(island?.geometry?.coordinates?.length).toBeGreaterThan(0);
  });

  it('rounds coordinates to 5 decimals', async () => {
    await build();
    const land = await readOutput('land.geojson');
    const values = JSON.stringify(land.features.map(f => f.geometry)).match(
      /-?\d+\.\d+/g,
    );
    expect(values).not.toBeNull();
    expect(values.some(value => value.split('.')[1].length > 5)).toBe(false);
    expect(values).toContain('33.90312');
  });

  it('writes the same bytes when run twice', async () => {
    await build();
    const first = await readAll();
    await build();
    expect(await readAll()).toEqual(first);
  });

  it('records the version and SHA-256 of each source file', async () => {
    const record = await build();
    expect(record.areas.folder).toBe(AREAS_FOLDER);
    expect(record.areas.version).toBe('20240520');
    expect(record.prefectures.version).toBe('20190125');
    for (const entry of [record.areas, record.prefectures]) {
      expect(Object.keys(entry.sha256).sort()).toEqual([
        '.dbf',
        '.shp',
        '.shx',
      ]);
      for (const digest of Object.values(entry.sha256)) {
        expect(digest).toMatch(/^[0-9a-f]{64}$/);
      }
    }
    expect(await readOutput('sources.json')).toEqual(record);
  });

  it('records the version given in the folder name', async () => {
    const folder = '20991231_AreaForecastLocalE_GIS';
    await rm(join(source, AREAS_FOLDER), {recursive: true});
    await writeShapefile(areas(), join(source, folder), 'a');
    const record = await build();
    expect(record.areas.folder).toBe(folder);
    expect(record.areas.version).toBe('20991231');
    expect(await readFile(join(out, 'NOTICE.txt'), 'utf8')).toContain(folder);
  });

  it('records the SHA-256 of each source file, .prj and .cpg too', async () => {
    const folder = join(source, AREAS_FOLDER);
    await writeFile(join(folder, 'a.prj'), 'GEOGCS["WGS 84"]');
    await writeFile(join(folder, 'a.cpg'), 'UTF-8');
    const record = await build();
    const extensions = ['.cpg', '.dbf', '.prj', '.shp', '.shx'];
    expect(Object.keys(record.areas.sha256).sort()).toEqual(extensions);
    for (const extension of extensions) {
      const bytes = await readFile(join(folder, 'a' + extension));
      expect(record.areas.sha256[extension], extension).toBe(sha256(bytes));
    }
  });

  it('writes NOTICE.txt with the folders, license and approvals', async () => {
    await build();
    const notice = await readFile(join(out, 'NOTICE.txt'), 'utf8');
    expect(notice).toContain(AREAS_FOLDER);
    expect(notice).toContain(PREFECTURES_FOLDER);
    expect(notice).toContain('Public Data License (Version 1.0)');
    expect(notice).toContain('Reiwa 7 Joshi No. 395');
  });

  it('writes only printable ASCII', async () => {
    await build();
    for (const [name, text] of Object.entries(await readAll())) {
      expect(text, name).not.toMatch(/[^\t\n\r -~]/);
    }
  });

  it('warns when the previous record is unreadable, and writes', async () => {
    await build();
    await writeFile(join(out, 'sources.json'), 'not JSON');
    const log = vi.fn();
    const record = await build({log});
    const lines = log.mock.calls.map(call => call.join(' '));
    expect(
      lines.some(line => /could not read .*sources\.json/.test(line)),
    ).toBe(true);
    expect(await readOutput('sources.json')).toEqual(record);
  });

  it('logs a changed hash and still writes', async () => {
    await build();
    const record = await readOutput('sources.json');
    record.areas.sha256['.dbf'] = '0'.repeat(64);
    await writeFile(join(out, 'sources.json'), JSON.stringify(record));
    const log = vi.fn();
    await build({log});
    const lines = log.mock.calls.map(call => call.join(' '));
    expect(
      lines.some(line =>
        /AreaForecastLocalE_GIS \.dbf changed: 0{64} -> [0-9a-f]{64}/.test(
          line,
        ),
      ),
    ).toBe(true);
    expect((await readOutput('sources.json')).areas.sha256['.dbf']).not.toBe(
      '0'.repeat(64),
    );
  });

  it('logs a source file that is gone', async () => {
    const cpg = join(source, AREAS_FOLDER, 'a.cpg');
    await writeFile(cpg, 'UTF-8');
    await build();
    await rm(cpg);
    const log = vi.fn();
    await build({log});
    const lines = log.mock.calls.map(call => call.join(' '));
    expect(
      lines.some(line => /\.cpg changed: [0-9a-f]{64} -> none/.test(line)),
    ).toBe(true);
  });

  it.each([
    [
      'a .dbf is missing',
      () => rm(join(source, AREAS_FOLDER, 'a.dbf')),
      {},
      /\.dbf/,
    ],
    [
      'the area count is wrong',
      async () => {},
      {expected: {...EXPECTED, areaFeatures: 6}},
      /6/,
    ],
    [
      'an area is in no prefecture',
      () =>
        writeShapefile(
          areas(box(133, 33.9, 133.003, 33.9031234)),
          join(source, AREAS_FOLDER),
          'a',
        ),
      {},
      /201/,
    ],
    [
      'two folders match',
      () =>
        writeShapefile(
          areas(),
          join(source, '20250101_AreaForecastLocalE_GIS'),
          'a',
        ),
      {},
      /more than one/,
    ],
    [
      'a kind of border is missing',
      async () => {
        const features = areas();
        features.features[3].geometry = box(131.1, 33, 131.8, 34);
        await writeShapefile(features, join(source, AREAS_FOLDER), 'a');
      },
      {},
      /missing border kinds: prefecture/,
    ],
    [
      'an area collapses to nothing',
      () =>
        writeShapefile(
          areas(box(131.9, 33.9, 131.900003, 33.900003)),
          join(source, AREAS_FOLDER),
          'a',
        ),
      {},
      /empty area.*201/,
    ],
    [
      'an area is in two prefectures',
      () =>
        writeShapefile(
          collection([
            ['01', box(130, 33, 131, 34)],
            ['02', box(130.6, 33, 132, 34)],
          ]),
          join(source, PREFECTURES_FOLDER),
          'p',
        ),
      {},
      /101/,
    ],
    [
      'a shape is empty',
      async () => {
        const features = areas();
        features.features.push({...features.features[0], geometry: null});
        await writeShapefile(features, join(source, AREAS_FOLDER), 'a');
      },
      {expected: {...EXPECTED, areaFeatures: 6}},
      /empty/,
    ],
    [
      'a prefecture code is empty',
      () =>
        writeShapefile(
          collection([
            ['', box(130, 33, 131, 34)],
            ['02', box(131, 33, 132, 34)],
          ]),
          join(source, PREFECTURES_FOLDER),
          'p',
        ),
      {},
      /prefecture code/,
    ],
    [
      'an area code is empty',
      async () => {
        const features = areas();
        features.features[2].properties.code = '';
        await writeShapefile(features, join(source, AREAS_FOLDER), 'a');
      },
      {},
      /area code/,
    ],
    [
      'writing a file fails',
      async () => {
        faults.set('writeFile', [path => basename(path) === 'NOTICE.txt']);
      },
      {},
      /injected writeFile/,
    ],
    [
      'moving the previous output aside fails',
      async () => {
        faults.set('rename', [
          path => basename(path).startsWith('.build-map-'),
        ]);
      },
      {},
      /injected rename/,
    ],
    [
      'moving the new output in fails',
      async () => {
        faults.set('rename', [path => path === out]);
      },
      {},
      /injected rename/,
    ],
  ])(
    'keeps the previous output when %s',
    async (description, change, options, error) => {
      await build();
      const before = await readAll();
      await change();
      await expect(build(options)).rejects.toThrow(error);
      expect(await readAll()).toEqual(before);
      const left = (await readdir(root)).filter(name =>
        name.startsWith('.build-map-'),
      );
      expect(left).toEqual([]);
    },
  );
});

describe('buildMap when putting the previous output back fails', () => {
  it('leaves the previous output aside and names it', async () => {
    await build();
    const before = await readAll();
    faults.set('rename', [path => path === out, path => path === out]);
    const error = await build().catch(caught => caught);
    expect(error).toBeInstanceOf(AggregateError);
    expect(error.errors).toHaveLength(2);
    for (const cause of error.errors) {
      expect(cause.message).toMatch(/injected rename failure/);
    }
    const aside = (await readdir(root)).filter(name =>
      name.endsWith('-previous'),
    );
    expect(aside).toHaveLength(1);
    expect(error.message).toContain(aside[0]);
    for (const [name, text] of Object.entries(before)) {
      expect(await readFile(join(root, aside[0], name), 'utf8'), name).toBe(
        text,
      );
    }
    const staging = (await readdir(root)).filter(
      name => name.startsWith('.build-map-') && !name.endsWith('-previous'),
    );
    expect(staging).toEqual([]);
  });
});

describe('buildMap when the previous output cannot be removed', () => {
  it('keeps the new output and warns', async () => {
    const previous = await build();
    await writeFile(join(source, AREAS_FOLDER, 'a.cpg'), 'UTF-8');
    faults.set('rm', [path => path.endsWith('-previous')]);
    const log = vi.fn();
    const record = await build({log});
    expect(record).not.toEqual(previous);
    expect(await readOutput('sources.json')).toEqual(record);
    const lines = log.mock.calls.map(call => call.join(' '));
    expect(lines.some(line => /could not remove .*-previous/.test(line))).toBe(
      true,
    );
  });
});

describe('buildMap with a work directory', () => {
  it('makes its temporary directories there, and leaves none', async () => {
    const work = join(root, 'work');
    const /** !Array<string> */ written = [];
    const /** !Array<string> */ backups = [];
    faults.set('writeFile', [
      path => {
        written.push(path);
        return false;
      },
    ]);
    faults.set('rename', [
      path => {
        if (path.endsWith('-previous')) {
          backups.push(path);
        }
        return false;
      },
    ]);
    await build({workDirectory: work});
    await build({workDirectory: work});
    expect(written.length).toBeGreaterThan(0);
    for (const path of written) {
      expect(dirname(dirname(path)), path).toBe(work);
    }
    // Both builds try to move the previous output aside; the first finds none.
    expect(backups).toHaveLength(2);
    for (const path of backups) {
      expect(dirname(path), path).toBe(work);
    }
    expect(await readdir(work)).toEqual([]);
    expect((await readdir(root)).sort()).toEqual(['out', 'source', 'work']);
  });
});

describe('findSource', () => {
  it('returns absolute paths for a relative directory', async () => {
    const found = await findSource(
      relative(process.cwd(), source),
      'AreaForecastLocalE',
    );
    for (const path of Object.values(found.paths)) {
      expect(isAbsolute(path), path).toBe(true);
    }
  });
});

describe('npm run map', () => {
  it('runs this script', async () => {
    const packageJson = JSON.parse(
      await readFile(new URL('../package.json', import.meta.url), 'utf8'),
    );
    expect(packageJson.scripts.map).toBe('node scripts/build-map.js');
  });
});
