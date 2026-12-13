// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview Builds the base map of the page from two shapefiles of the
 * JMA GIS data of forecast areas, put by hand in web/map-source, and writes
 * it to web/public/map, which the build copies into dist/map.
 */

import {createHash} from 'node:crypto';
import {
  mkdir,
  mkdtemp,
  readFile,
  readdir,
  rename,
  rm,
  writeFile,
} from 'node:fs/promises';
import {dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';
import mapshaper from 'mapshaper';

const WEB = fileURLToPath(new URL('..', import.meta.url));
const SOURCE_DIRECTORY = join(WEB, 'map-source');
const OUT_DIRECTORY = join(WEB, 'public', 'map');

/**
 * The number of shapes expected in the sources.
 * @typedef {{
 *   areaFeatures: number,
 *   areaCodes: number,
 *   prefectures: number
 * }} Expected
 */

/** @const {!Expected} */
const EXPECTED = Object.freeze({
  areaFeatures: 194,
  areaCodes: 188,
  prefectures: 47,
});

/**
 * The simplification interval, in meters.
 * @const {number}
 */
const INTERVAL = 20;

/**
 * The area of the smallest island kept, in square meters. Land that shares an
 * edge with other land is kept, however small, and so is an island with a
 * hole.
 * @const {number}
 */
const MIN_ISLAND_AREA = 10000;

/**
 * The names of the datasets, as in the names of their folders.
 * @const {{areas: string, prefectures: string}}
 */
const DATASETS = Object.freeze({
  areas: 'AreaForecastLocalE',
  prefectures: 'AreaInformationPrefectureEarthquake',
});

const REQUIRED = Object.freeze(['.shp', '.shx', '.dbf']);
const OPTIONAL = Object.freeze(['.prj', '.cpg']);
const KINDS = Object.freeze(['area', 'prefecture']);
// The header of a .shx file is 100 bytes, followed by 8 bytes per shape: the
// offset of its record in the .shp, in 16-bit words, and its length.
const SHX_HEADER = 100;
const SHX_RECORD = 8;
// A record of a .shp starts with 8 bytes of number and length, then the
// shape type, which is 0 for a null shape.
const SHP_RECORD_HEADER = 8;
const NULL_SHAPE = 0;
// The codes of the areas and the prefectures are decimal digits.
const CODE = /^\d+$/;
const POLYGONS = Object.freeze(['Polygon', 'MultiPolygon']);
const LINES = Object.freeze(['LineString', 'MultiLineString']);

const NOTICE_TEMPLATE = `Base map data for the shindo-est web page

land.geojson and borders.geojson were derived from the following GIS datasets
published by the Japan Meteorological Agency (JMA) on its GIS data of
forecast areas page (https://www.data.jma.go.jp/developer/gis.html):

  Earthquake information, subdivided areas: {areas}
  Earthquake information, prefectures: {prefectures}
  (used only to identify the prefecture of each area)

License: Public Data License (Version 1.0)
(https://www.digital.go.jp/resources/open_data/public_data_license_v1.0),
which is compatible with CC BY 4.0. The MIT License of the shindo-est code
does not apply to these files.

The source data were modified by shindo-est, not by JMA: islands smaller than
10,000 square meters were removed, the areas were simplified with mapshaper,
the boundaries between areas and between prefectures were extracted from the
area geometries, and the areas were merged into a single land geometry with
the original attributes removed. sources.json records the SHA-256 hash of each
source file.

JMA provides the following notice on the page linked above (unofficial
English translation): "In preparing this map, the Digital Map 25000 (Spatial
Data Framework), the Digital Map (Basic Geospatial Information), and the
Digital Japan Basic Map (Map Information) published by the Geospatial
Information Authority of Japan were used with the approval of the
Director-General of the Geospatial Information Authority of Japan. (Approval
numbers: Heisei 30 Joshi No. 401, Reiwa 2 Joshi No. 125, Reiwa 3 Joshi No. 90,
Reiwa 3 Joshi No. 123, Reiwa 3 Joshi No. 648, Reiwa 4 Joshi No. 437, Reiwa 5
Joshi No. 71, Reiwa 6 Joshi No. 382, Reiwa 7 Joshi No. 395)"
`;

/**
 * A shapefile found in a source folder.
 * @typedef {{
 *   folder: string,
 *   version: string,
 *   paths: !Object<string, string>
 * }} Source
 */

/**
 * The version and the SHA-256 of each file of a source.
 * @typedef {{
 *   folder: string,
 *   version: string,
 *   sha256: !Object<string, string>
 * }} SourceRecord
 */

/**
 * Finds the shapefile of a dataset: the only .shp in the only folder named
 * `<YYYYMMDD>_<dataset>_GIS`.
 * @param {string} sourceDirectory
 * @param {string} dataset
 * @return {!Promise<!Source>}
 * @throws {!Error} There is not exactly one such folder or .shp, or the .shx
 *     or .dbf of the .shp is missing.
 */
export async function findSource(sourceDirectory, dataset) {
  const pattern = new RegExp(`^(\\d{8})_${dataset}_GIS$`);
  const entries = await readdir(sourceDirectory, {withFileTypes: true});
  const folders = entries.filter(
    entry => entry.isDirectory() && pattern.test(entry.name),
  );
  if (folders.length === 0) {
    throw new Error(
      `no folder <YYYYMMDD>_${dataset}_GIS in ${sourceDirectory}`,
    );
  }
  if (folders.length > 1) {
    throw new Error(
      `more than one folder of ${dataset}: ` +
        folders.map(folder => folder.name).join(', '),
    );
  }
  const folder = folders[0].name;
  const directory = resolve(sourceDirectory, folder);
  const files = await readdir(directory);
  const shapes = files.filter(name => name.toLowerCase().endsWith('.shp'));
  if (shapes.length !== 1) {
    throw new Error(`${folder} has ${shapes.length} .shp files, not 1`);
  }
  const base = shapes[0].slice(0, -'.shp'.length);
  const /** !Object<string, string> */ paths = {};
  for (const extension of [...REQUIRED, ...OPTIONAL]) {
    const name = files.find(
      file => file.toLowerCase() === (base + extension).toLowerCase(),
    );
    if (name !== undefined) {
      paths[extension] = join(directory, name);
    } else if (REQUIRED.includes(extension)) {
      throw new Error(`${folder} has no ${extension} for its .shp`);
    }
  }
  return {folder, version: pattern.exec(folder)[1], paths};
}

/**
 * Returns the version and the SHA-256 of each file of a source.
 * @param {!Source} source
 * @return {!Promise<!SourceRecord>}
 */
async function hashSource(source) {
  const /** !Object<string, string> */ sha256 = {};
  for (const extension of Object.keys(source.paths).sort()) {
    const bytes = await readFile(source.paths[extension]);
    sha256[extension] = createHash('sha256').update(bytes).digest('hex');
  }
  return {folder: source.folder, version: source.version, sha256};
}

/**
 * Counts the records of a shapefile, and those that hold no shape.
 * @param {!Buffer} shp
 * @param {!Buffer} shx
 * @return {{shapes: number, empty: number}}
 */
function countShapes(shp, shx) {
  const shapes = (shx.length - SHX_HEADER) / SHX_RECORD;
  let empty = 0;
  for (let i = 0; i < shapes; i++) {
    const offset = shx.readInt32BE(SHX_HEADER + i * SHX_RECORD) * 2;
    if (shp.readInt32LE(offset + SHP_RECORD_HEADER) === NULL_SHAPE) {
      empty++;
    }
  }
  return {shapes, empty};
}

/**
 * Checks the count of a shapefile against the number expected.
 * @param {string} name The name of the count, for the message.
 * @param {{shapes: number, empty: number}} count
 * @param {number} expected
 * @throws {!Error} The number of shapes is not the one expected, or a shape
 *     is empty.
 */
function checkCount(name, {shapes, empty}, expected) {
  if (shapes !== expected) {
    throw new Error(`${name}: ${shapes} shapes, not ${expected}`);
  }
  if (empty > 0) {
    throw new Error(`${name}: ${empty} empty shapes`);
  }
}

/**
 * Tells whether a geometry is of one of the given types and has coordinates.
 * @param {?Object} geometry
 * @param {!ReadonlyArray<string>} types
 * @return {boolean}
 */
function hasShape(geometry, types) {
  return types.includes(geometry?.type) && geometry.coordinates?.length > 0;
}

/**
 * Reads the .shp, .shx and .dbf of a source under ASCII names, so that
 * mapshaper never sees the Japanese file names.
 * @param {!Source} source
 * @param {string} name
 * @return {!Promise<!Object<string, !Buffer>>}
 */
async function readShapefile(source, name) {
  const /** !Object<string, !Buffer> */ files = {};
  for (const extension of REQUIRED) {
    files[name + extension] = await readFile(source.paths[extension]);
  }
  return files;
}

/**
 * Returns the geometries of a GeoJSON output of mapshaper, which is a
 * FeatureCollection or a GeometryCollection.
 * @param {string|!Buffer} text
 * @return {!Array<!Object>}
 */
function geometries(text) {
  const value = JSON.parse(String(text));
  return value.type === 'GeometryCollection'
    ? value.geometries
    : value.features.map(feature => feature.geometry);
}

/**
 * Converts the areas into the land and the borders. The areas are merged by
 * code, each is given the prefecture that contains its inner point, islands
 * smaller than the minimum are removed, and the areas are split into their
 * islands and simplified once, so that the land and every line share their
 * vertices, and no island is simplified away.
 * The land is one feature with no properties, the outline of which is the
 * coast. Land with an empty code is in no area: it is part of the land, but
 * no border is drawn between it and the areas.
 * @param {!Source} areas
 * @param {!Source} prefectures
 * @param {{
 *   interval: (number|undefined),
 *   minIslandArea: (number|undefined),
 *   expected: (!Expected|undefined)
 * }=} options
 * @return {!Promise<{land: !Object, borders: !Object}>}
 * @throws {!Error} A count is not the expected one, a shape is empty, a code
 *     is not decimal digits, an area is not in exactly one prefecture, the
 *     land is not one shape, or a kind of border is missing.
 */
async function convert(
  areas,
  prefectures,
  {
    interval = INTERVAL,
    minIslandArea = MIN_ISLAND_AREA,
    expected = EXPECTED,
  } = {},
) {
  const input = {
    ...(await readShapefile(areas, 'areas')),
    ...(await readShapefile(prefectures, 'prefectures')),
  };
  checkCount(
    'areaFeatures',
    countShapes(input['areas.shp'], input['areas.shx']),
    expected.areaFeatures,
  );
  checkCount(
    'prefectures',
    countShapes(input['prefectures.shp'], input['prefectures.shx']),
    expected.prefectures,
  );
  const commands = [
    '-i areas.shp prefectures.shp combine-files encoding=utf8',
    '-rename-fields pref=code target=prefectures',
    '-dissolve code target=areas',
    '-join prefectures target=areas point-method fields=pref ' +
      "calc='matches=count()'",
    '-drop target=prefectures',
    // An area that is only small islands is left with no shape, and stops
    // the build below.
    `-filter-islands min-area=${minIslandArea} target=areas`,
    // keep-shapes keeps one ring of each feature, so each island is made a
    // feature of its own.
    '-explode target=areas',
    `-simplify interval=${interval} keep-shapes target=areas`,
    // Land with no code is in no area: no line is drawn between it and an
    // area.
    "-innerlines where='!!A.code && !!B.code && A.pref === B.pref' " +
      'target=areas + name=area',
    "-innerlines where='!!A.code && !!B.code && A.pref !== B.pref' " +
      'target=areas + name=prefecture',
    '-dissolve target=areas + name=land',
    '-o format=geojson precision=0.00001 target=areas,area,prefecture,land',
  ];
  const output = await mapshaper.applyCommands(commands.join(' '), input);

  const features = JSON.parse(String(output['areas.json'])).features;
  /**
   * Tells whether a feature is in an area. Some land of the sources, such as
   * small islands, has an empty code.
   * @param {!Object} feature
   * @return {boolean}
   */
  const inArea = feature => (feature.properties.code ?? '') !== '';
  const merged = features.filter(inArea);
  const noArea = features.filter(feature => !inArea(feature));
  const codes = new Set(merged.map(feature => feature.properties.code));
  if (codes.size !== expected.areaCodes) {
    throw new Error(
      `areaCodes: ${codes.size} codes, not ${expected.areaCodes}`,
    );
  }
  if (noArea.some(feature => !hasShape(feature.geometry, POLYGONS))) {
    throw new Error('the land in no area is empty');
  }
  /**
   * Returns the codes of the areas that pass a test, each once, joined by
   * commas.
   * @param {function(!Object, ?Object): boolean} test Takes the properties
   *     and the geometry of an area.
   * @return {string}
   */
  const codesWhere = test =>
    [
      ...new Set(
        merged
          .filter(feature => test(feature.properties, feature.geometry))
          .map(feature => JSON.stringify(feature.properties.code)),
      ),
    ].join(', ');
  const badCodes = codesWhere(({code}) => !CODE.test(String(code ?? '')));
  if (badCodes !== '') {
    throw new Error(`invalid area codes: ${badCodes}`);
  }
  const homeless = codesWhere(({matches}) => (matches ?? 0) === 0);
  if (homeless !== '') {
    throw new Error(`areas without a prefecture: ${homeless}`);
  }
  const shared = codesWhere(({matches}) => matches > 1);
  if (shared !== '') {
    throw new Error(`areas in more than one prefecture: ${shared}`);
  }
  const badPrefectures = codesWhere(
    ({pref}) => typeof pref !== 'string' || !CODE.test(pref),
  );
  if (badPrefectures !== '') {
    throw new Error(`areas with an invalid prefecture code: ${badPrefectures}`);
  }
  // Simplifying and rounding can reduce a tiny area to nothing.
  const emptyAreas = codesWhere(
    (properties, geometry) => !hasShape(geometry, POLYGONS),
  );
  if (emptyAreas !== '') {
    throw new Error(`empty area geometries: ${emptyAreas}`);
  }
  const assigned = new Set(merged.map(feature => feature.properties.pref));
  if (assigned.size !== expected.prefectures) {
    throw new Error(
      `the areas are in ${assigned.size} prefectures, ` +
        `not ${expected.prefectures}`,
    );
  }

  const shapes = geometries(output['land.json']);
  if (shapes.length !== 1 || !hasShape(shapes[0], POLYGONS)) {
    throw new Error('the land is not one shape');
  }
  const land = {
    type: 'FeatureCollection',
    features: [{type: 'Feature', properties: {}, geometry: shapes[0]}],
  };
  const borders = {
    type: 'FeatureCollection',
    features: KINDS.flatMap(kind =>
      geometries(output[`${kind}.json`]).map(geometry => ({
        type: 'Feature',
        properties: {kind},
        geometry,
      })),
    ),
  };
  const emptyLines = borders.features
    .filter(feature => !hasShape(feature.geometry, LINES))
    .map(feature => feature.properties.kind);
  if (emptyLines.length > 0) {
    throw new Error(`empty border geometries: ${emptyLines.join(', ')}`);
  }
  const missingKinds = KINDS.filter(
    kind => !borders.features.some(feature => feature.properties.kind === kind),
  );
  if (missingKinds.length > 0) {
    throw new Error(`missing border kinds: ${missingKinds.join(', ')}`);
  }
  return {land, borders};
}

/**
 * Returns the text of NOTICE.txt for the sources of a record.
 * @param {{areas: !SourceRecord, prefectures: !SourceRecord}} record
 * @return {string}
 */
function noticeText(record) {
  return NOTICE_TEMPLATE.replace('{areas}', record.areas.folder).replace(
    '{prefectures}',
    record.prefectures.folder,
  );
}

/**
 * Reads the record of the previous build, or returns null if there is none.
 * A record that cannot be read or parsed is logged and taken as none.
 * @param {string} outDirectory
 * @param {function(string): void} log
 * @return {!Promise<?Object<string, !SourceRecord>>}
 */
async function readPrevious(outDirectory, log) {
  const path = join(outDirectory, 'sources.json');
  try {
    return JSON.parse(await readFile(path, 'utf8'));
  } catch (error) {
    if (error.code !== 'ENOENT') {
      log(`build-map: could not read ${path}: ${error.message}`);
    }
    return null;
  }
}

/**
 * Logs each source file whose SHA-256 differs from the previous build.
 * @param {?Object<string, !SourceRecord>} previous
 * @param {{areas: !SourceRecord, prefectures: !SourceRecord}} record
 * @param {function(string): void} log
 */
function logChanges(previous, record, log) {
  if (previous === null) {
    return;
  }
  for (const [name, entry] of Object.entries(record)) {
    const before = previous[name]?.sha256 ?? {};
    const extensions = new Set([
      ...Object.keys(before),
      ...Object.keys(entry.sha256),
    ]);
    for (const extension of [...extensions].sort()) {
      const old = before[extension];
      const digest = entry.sha256[extension];
      if (old !== digest) {
        log(
          `build-map: ${entry.folder} ${extension} changed: ` +
            `${old ?? 'none'} -> ${digest ?? 'none'}`,
        );
      }
    }
  }
}

/**
 * Removes a directory, or logs that it could not.
 * @param {string} path
 * @param {function(string): void} log
 * @return {!Promise<void>}
 */
async function removeOrLog(path, log) {
  try {
    await rm(path, {recursive: true, force: true});
  } catch (error) {
    log(`build-map: could not remove ${path}: ${error.message}`);
  }
}

/**
 * Builds the map from the sources in a directory and puts land.geojson,
 * borders.geojson, sources.json and NOTICE.txt in an output directory,
 * replacing it as a whole. The new files are written to a temporary
 * directory in the work directory, which must be on the same file system as
 * the output, and the previous output is moved there while the new one is
 * renamed in. If any step fails, the previous output is put back as it was.
 * If putting it back fails too, or the process is killed while the
 * directories are being renamed, the previous output is left in a directory
 * named .build-map-*-previous in the work directory, which the error names.
 * If that directory cannot be removed after the new output is in place, it
 * is logged and left.
 * @param {{
 *   sourceDirectory: string,
 *   outDirectory: string,
 *   workDirectory: (string|undefined),
 *   interval: (number|undefined),
 *   minIslandArea: (number|undefined),
 *   expected: (!Expected|undefined),
 *   log: ((function(string): void)|undefined)
 * }} options
 * @return {!Promise<{areas: !SourceRecord, prefectures: !SourceRecord}>}
 */
export async function buildMap({
  sourceDirectory,
  outDirectory,
  workDirectory = dirname(outDirectory),
  interval = INTERVAL,
  minIslandArea = MIN_ISLAND_AREA,
  expected = EXPECTED,
  log = console.log,
}) {
  const areas = await findSource(sourceDirectory, DATASETS.areas);
  const prefectures = await findSource(sourceDirectory, DATASETS.prefectures);
  const record = {
    areas: await hashSource(areas),
    prefectures: await hashSource(prefectures),
  };
  const {land, borders} = await convert(areas, prefectures, {
    interval,
    minIslandArea,
    expected,
  });
  logChanges(await readPrevious(outDirectory, log), record, log);

  await mkdir(dirname(outDirectory), {recursive: true});
  await mkdir(workDirectory, {recursive: true});
  const staging = await mkdtemp(join(workDirectory, '.build-map-'));
  const backup = `${staging}-previous`;
  let moved = false;
  try {
    await writeFile(join(staging, 'land.geojson'), JSON.stringify(land) + '\n');
    await writeFile(
      join(staging, 'borders.geojson'),
      JSON.stringify(borders) + '\n',
    );
    await writeFile(
      join(staging, 'sources.json'),
      JSON.stringify(record, null, 2) + '\n',
    );
    await writeFile(join(staging, 'NOTICE.txt'), noticeText(record));
    try {
      await rename(outDirectory, backup);
      moved = true;
    } catch (error) {
      if (error.code !== 'ENOENT') {
        throw error;
      }
    }
    await rename(staging, outDirectory);
  } catch (error) {
    const errors = [error];
    if (moved) {
      try {
        await rename(backup, outDirectory);
      } catch (restoreError) {
        errors.push(restoreError);
      }
    }
    await removeOrLog(staging, log);
    if (errors.length > 1) {
      throw new AggregateError(
        errors,
        `could not put the previous output back; it is in ${backup}`,
      );
    }
    throw error;
  }
  if (moved) {
    await removeOrLog(backup, log);
  }
  return record;
}

/**
 * Builds the map from web/map-source, or the directory given by --source,
 * into web/public/map, and prints the size of each file.
 * @return {!Promise<void>}
 */
async function main() {
  const {values} = parseArgs({options: {source: {type: 'string'}}});
  const sourceDirectory = resolve(values.source ?? SOURCE_DIRECTORY);
  // The temporary directories are made in web/, outside public/, so that one
  // left by a failure is not copied into dist/.
  await buildMap({
    sourceDirectory,
    outDirectory: OUT_DIRECTORY,
    workDirectory: WEB,
  });
  for (const name of await readdir(OUT_DIRECTORY)) {
    const bytes = await readFile(join(OUT_DIRECTORY, name));
    console.log(`${name}: ${bytes.length} bytes`);
  }
}

if (resolve(process.argv[1] ?? '') === fileURLToPath(import.meta.url)) {
  main().catch(error => {
    console.error(`build-map: ${error.message}`);
    for (const cause of error.errors ?? []) {
      console.error(`build-map:   ${cause.message}`);
    }
    process.exit(1);
  });
}
