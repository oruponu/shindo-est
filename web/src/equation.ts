// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

/**
 * @fileoverview The attenuation relation the page compares the models with.
 *
 * The peak ground velocity on Vs 600 m/s bedrock follows Si and Midorikawa
 * (1999) with the crustal coefficient for every quake, Mw = Mj - 0.171, and
 * the fault distance taken as the hypocentral distance less half the fault
 * length 10 ** (0.5 Mw - 1.85), at least 3 km. The surface velocity is that
 * times the ARV times 0.9, and the instrumental intensity is
 * 2.68 + 1.72 log10(PGV) (Midorikawa et al. 1999). No station or deep-quake
 * correction is applied.
 *
 * The relation was fitted to quakes of Mw 5.8 to 8.3 and depths of 6 to
 * 120 km, at hypocentral distances up to a limit for each Mw tier (Si and
 * Midorikawa 1999, Journal of Structural and Construction Engineering, AIJ,
 * vol. 64, no. 523, doi:10.3130/aijs.64.63_2). Outside that range it is
 * still computed, as an extrapolation, and withinRange marks the sites
 * inside it.
 *
 * The magnitude, the depth, and the logarithms of the hypocentral distance
 * and the ARV pass through float32, as the models' features do in training,
 * so that the results match the reference implementation the tests' expected
 * values come from (fixtures/equation/README.md).
 */

import type {MethodClasses} from './compare';
import {STATUS_INVALID_INPUT, STATUS_OK} from './intensity';
import {equationComputed} from './panels';
import type {Hypocenter} from './quake';
import type {SiteSet} from './sites';

/** The result of the relation at each site. */
export interface EquationResult {
  /** The class of each site, 0 to 9, or -1 where it was not computed. */
  intensityClass: Int32Array;
  /** The instrumental intensity of each site, or NaN. */
  instrumental: Float64Array;
  /** 1 where the site is within the data the relation was fitted to. */
  withinRange: Uint8Array;
}

/** Mw is Mj less this (Utsu 1982). */
const MJ_TO_MW_OFFSET = 0.171;
/** The surface PGV is the bedrock PGV times the ARV times this. */
const ARV_FACTOR = 0.9;
/** The smallest fault distance in kilometers. */
const MIN_FAULT_DISTANCE = 3;
/** The smallest hypocentral distance in kilometers, as in the features. */
const MIN_HYPOCENTRAL_DISTANCE = 1;

/** The Mw and depth (km) of the data the relation was fitted to. */
const MW_RANGE = [5.8, 8.3] as const;
const DEPTH_RANGE = [6, 120] as const;
/**
 * The largest hypocentral distance of the data in kilometers, from the
 * smallest Mw of each tier, largest first; LAST_DISTANCE_LIMIT applies below
 * them all.
 */
const DISTANCE_LIMITS: ReadonlyArray<readonly [number, number]> = [
  [7.0, 300],
  [6.6, 200],
  [6.3, 150],
];
const LAST_DISTANCE_LIMIT = 100;

/** The mean radius of the Earth in kilometers (shindo-est geodesy.rs). */
const EARTH_RADIUS = 6371.008;
/** The ratio of the minor to the major axis of GRS80. */
const AXIS_RATIO = 1 - 1 / 298.257222101;
const RADIANS = Math.PI / 180;

/** The lower bound of each class from 1 to 9 (shindo-est intensity.rs). */
const CLASS_BOUNDS = [0.5, 1.5, 2.5, 3.5, 4.5, 5, 5.5, 6, 6.5];

/**
 * Returns the largest hypocentral distance in kilometers within the data the
 * relation was fitted to, or 0 when the magnitude or the depth is outside it.
 * The bounds are included; an Mw between two tiers takes the smaller limit.
 *
 * @param magnitude The JMA magnitude.
 * @param depth The depth in kilometers.
 */
export function rangeLimit(magnitude: number, depth: number): number {
  const inside =
    magnitude >= MW_RANGE[0] + MJ_TO_MW_OFFSET &&
    magnitude <= MW_RANGE[1] + MJ_TO_MW_OFFSET &&
    depth >= DEPTH_RANGE[0] &&
    depth <= DEPTH_RANGE[1];
  if (!inside) {
    return 0;
  }
  for (const [lowMw, limit] of DISTANCE_LIMITS) {
    if (magnitude >= lowMw + MJ_TO_MW_OFFSET) {
      return limit;
    }
  }
  return LAST_DISTANCE_LIMIT;
}

/**
 * Applies the relation to every site. A site whose coordinates or ARV are
 * invalid gets class -1; so does every site when the depth is negative,
 * deeper than EQUATION_DEPTH_LIMIT or unknown, or the magnitude is not a
 * positive number, or the epicenter is invalid.
 *
 * @param hypocenter The hypocenter.
 * @param sites The coordinates and the ARV of each site.
 * @throws RangeError The site arrays differ in length.
 */
export function attenuation(
  hypocenter: Hypocenter,
  sites: Pick<SiteSet, 'latitude' | 'longitude' | 'arv'>,
): EquationResult {
  const count = sites.latitude.length;
  if (sites.longitude.length !== count || sites.arv.length !== count) {
    throw new RangeError(
      `the sites have ${count} latitudes, ${sites.longitude.length}` +
        ` longitudes and ${sites.arv.length} ARVs`,
    );
  }
  const result: EquationResult = {
    intensityClass: new Int32Array(count).fill(-1),
    instrumental: new Float64Array(count).fill(NaN),
    withinRange: new Uint8Array(count),
  };
  const {latitude, longitude, depth, magnitude} = hypocenter;
  if (
    !validPosition(latitude, longitude) ||
    !equationComputed(depth) ||
    !Number.isFinite(magnitude) ||
    !(magnitude > 0)
  ) {
    return result;
  }
  const epicenter = direction(latitude, longitude);
  const mw = Math.fround(magnitude) - MJ_TO_MW_OFFSET;
  const halfLength = 0.5 * 10 ** (0.5 * mw - 1.85);
  const nearTerm = 0.0028 * 10 ** (0.5 * mw);
  const base = 0.58 * mw + 0.0038 * Math.fround(depth) - 1.29;
  const limit = rangeLimit(magnitude, depth);
  for (let i = 0; i < count; ++i) {
    const arv = sites.arv[i];
    if (
      !validPosition(sites.latitude[i], sites.longitude[i]) ||
      !Number.isFinite(arv) ||
      !(arv > 0)
    ) {
      continue;
    }
    const hypocentral = throughFloat32(
      Math.max(
        MIN_HYPOCENTRAL_DISTANCE,
        hypocentralDistance(
          epicenter,
          depth,
          direction(sites.latitude[i], sites.longitude[i]),
        ),
      ),
    );
    const fault = Math.max(MIN_FAULT_DISTANCE, hypocentral - halfLength);
    const logPgv600 = base - Math.log10(fault + nearTerm) - 0.002 * fault;
    const intensity =
      2.68 + 1.72 * (logPgv600 + Math.log10(throughFloat32(arv) * ARV_FACTOR));
    if (!Number.isFinite(intensity)) {
      continue;
    }
    result.instrumental[i] = intensity;
    result.intensityClass[i] = intensityClass(intensity);
    result.withinRange[i] = hypocentral <= limit ? 1 : 0;
  }
  return result;
}

/**
 * Returns the classes of a result in the form compareMethods takes: the
 * sites without a class get STATUS_INVALID_INPUT.
 */
export function toMethodClasses(result: EquationResult): MethodClasses {
  return {
    status: Int32Array.from(result.intensityClass, value =>
      value >= 0 ? STATUS_OK : STATUS_INVALID_INPUT,
    ),
    intensityClass: result.intensityClass,
  };
}

function validPosition(latitude: number, longitude: number): boolean {
  return (
    Number.isFinite(latitude) &&
    Math.abs(latitude) <= 90 &&
    Number.isFinite(longitude) &&
    Math.abs(longitude) <= 180
  );
}

/** Returns the unit vector of a point, with the GRS80 geocentric latitude. */
function direction(latitude: number, longitude: number): number[] {
  const geocentric = Math.atan(
    AXIS_RATIO * AXIS_RATIO * Math.tan(latitude * RADIANS),
  );
  const lon = longitude * RADIANS;
  const cos = Math.cos(geocentric);
  return [cos * Math.cos(lon), cos * Math.sin(lon), Math.sin(geocentric)];
}

/**
 * Returns the hypocentral distance in kilometers on a sphere, as shindo-est
 * geodesy.rs computes it.
 */
function hypocentralDistance(
  epicenter: readonly number[],
  depth: number,
  site: readonly number[],
): number {
  const dx = epicenter[0] - site[0];
  const dy = epicenter[1] - site[1];
  const dz = epicenter[2] - site[2];
  const chordSquared = dx * dx + dy * dy + dz * dz;
  return Math.sqrt(
    depth * depth + (EARTH_RADIUS - depth) * EARTH_RADIUS * chordSquared,
  );
}

/** Rounds a positive value through its float32 logarithm. */
function throughFloat32(value: number): number {
  return 10 ** Math.fround(Math.log10(value));
}

/** Returns the class of an instrumental intensity; bounds are included. */
function intensityClass(instrumental: number): number {
  let level = 0;
  while (level < CLASS_BOUNDS.length && instrumental >= CLASS_BOUNDS[level]) {
    ++level;
  }
  return level;
}
