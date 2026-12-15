// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {describe, expect, it} from 'vitest';

import {epicenterName, parseQuake} from './quake';

const FIXTURE = readFileSync(
  new URL('../fixtures/quake-fixture.json', import.meta.url),
  'utf8',
);

/** Returns the fixture with some fields replaced. */
function fixtureWith(changes: Record<string, unknown>): string {
  return JSON.stringify({...JSON.parse(FIXTURE), ...changes});
}

describe('parseQuake', () => {
  it('reads the fixture', () => {
    const quake = parseQuake(FIXTURE);
    expect(quake.id).toBe('20260101120000');
    expect(quake.originTime).toBe('2026-01-01T12:00:00.0+09:00');
    expect(quake.epicenterName).toBe('Fixture');
    expect(quake.hypocenter).toEqual({
      latitude: 35.02,
      longitude: 140.02,
      depth: 80,
      magnitude: 6.5,
    });
    expect(quake.operating).toHaveLength(7);
    expect(quake.observations.get('7654301')).toBe(4);
    expect(quake.observations.size).toBe(4);
    expect(quake.unmatchedStations).toBe(1);
    expect(quake.unknownClasses).toBe(0);
  });

  it('rejects text that is not JSON', () => {
    expect(() => {
      parseQuake('number,arv\n');
    }).toThrow(/JSON/);
  });

  it('rejects another format', () => {
    expect(() => {
      parseQuake(fixtureWith({format: 'x'}));
    }).toThrow(/format/);
  });

  it('rejects a class out of range', () => {
    const text = fixtureWith({
      observations: [{station: '7654301', class: 10}],
    });
    expect(() => {
      parseQuake(text);
    }).toThrow(/class/);
  });

  it('rejects a duplicated operating station', () => {
    const text = fixtureWith({operating: ['7654301', '7654301']});
    expect(() => {
      parseQuake(text);
    }).toThrow(/operating/);
  });

  it('rejects a duplicated observed station', () => {
    const text = fixtureWith({
      observations: [
        {station: '7654301', class: 2},
        {station: '7654301', class: 3},
      ],
    });
    expect(() => {
      parseQuake(text);
    }).toThrow(/observations/);
  });

  it('rejects a hypocenter that is not finite', () => {
    const text = fixtureWith({
      hypocenter: {latitude: 35, longitude: 140, depth: '19 km', magnitude: 7},
    });
    expect(() => {
      parseQuake(text);
    }).toThrow(/depth/);
  });

  it('rejects a latitude or longitude out of range', () => {
    const latitude = fixtureWith({
      hypocenter: {latitude: 91, longitude: 140, depth: 19, magnitude: 7},
    });
    const longitude = fixtureWith({
      hypocenter: {latitude: 35, longitude: -181, depth: 19, magnitude: 7},
    });
    expect(() => {
      parseQuake(latitude);
    }).toThrow(/hypocenter\.latitude/);
    expect(() => {
      parseQuake(longitude);
    }).toThrow(/hypocenter\.longitude/);
  });

  it('rejects a count that is not a whole number', () => {
    expect(() => {
      parseQuake(fixtureWith({unmatched_stations: -1}));
    }).toThrow(/unmatched_stations/);
  });

  it('rejects an origin time that is not an ISO 8601 time', () => {
    for (const originTime of ['', '2026-13-01T00:00:00+09:00', '26 Jul 2026']) {
      expect(() => {
        parseQuake(fixtureWith({origin_time: originTime}));
      }).toThrow(/origin_time/);
    }
  });

  it('rejects a name that is not text', () => {
    expect(() => {
      parseQuake(fixtureWith({epicenter_name: 3}));
    }).toThrow(/epicenter_name/);
  });

  it('reads the English name, which may be left out', () => {
    expect(parseQuake(FIXTURE).epicenterNameEn).toBeNull();
    expect(
      parseQuake(fixtureWith({epicenter_name_en: 'Off Fixture'}))
        .epicenterNameEn,
    ).toBe('Off Fixture');
  });

  it('rejects an English name that is empty or not text', () => {
    for (const name of ['', 3]) {
      expect(() => {
        parseQuake(fixtureWith({epicenter_name_en: name}));
      }).toThrow(/epicenter_name_en/);
    }
  });
});

describe('epicenterName', () => {
  it('names the epicenter in the language, or in Japanese without English', () => {
    const named = parseQuake(fixtureWith({epicenter_name_en: 'Off Fixture'}));
    expect(epicenterName(named, 'en')).toBe('Off Fixture');
    expect(epicenterName(named, 'ja')).toBe('Fixture');
    expect(epicenterName(parseQuake(FIXTURE), 'en')).toBe('Fixture');
  });
});
