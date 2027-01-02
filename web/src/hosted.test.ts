// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {afterEach, describe, expect, it, vi} from 'vitest';

import {
  AutoLoad,
  DATA_FORMAT,
  DataIndex,
  Fetcher,
  ModelEntry,
  dataFetcher,
  fetchDataFile,
  indexFetcher,
  loadDataIndex,
  parseDataIndex,
} from './hosted';

const stationTermModel: ModelEntry = {
  id: 'station-term',
  file: 'station-term.bin',
  name: {ja: 'Station model (ja)', en: 'Station model'},
  shown: true,
};

const noArvModel: ModelEntry = {
  id: 'no-arv-2',
  file: 'no-arv.bin',
  name: {ja: 'Plain model (ja)', en: 'Plain model'},
  shown: false,
};

const valid: DataIndex = {
  format: DATA_FORMAT,
  models: [stationTermModel, noArvModel],
  stations: 'code_p.dat',
  stationListDate: '2026-12-01',
  quakes: ['quake-1.json', 'quake-2.json'],
};

function withValue(key: string, value: unknown): string {
  return JSON.stringify({...valid, [key]: value});
}

/** Returns the index with one value of its second model replaced. */
function withModelValue(key: string, value: unknown): string {
  return withValue('models', [stationTermModel, {...noArvModel, [key]: value}]);
}

describe('parseDataIndex', () => {
  it('parses a data index with its models in the order written', () => {
    expect(parseDataIndex(JSON.stringify(valid))).toEqual(valid);
    const reversed = [noArvModel, stationTermModel];
    expect(parseDataIndex(withValue('models', reversed)).models).toEqual(
      reversed,
    );
  });

  it.each([
    '../model.bin',
    '/model.bin',
    'https://example.com/m.bin',
    'a/b.bin',
    'a\\b',
    'c:model.bin',
    '.',
    '..',
    '',
  ])('refuses the file name %j', name => {
    expect(() => parseDataIndex(withModelValue('file', name))).toThrow(/name/);
    expect(() => parseDataIndex(withValue('stations', name))).toThrow(/name/);
    expect(() => parseDataIndex(withValue('quakes', [name]))).toThrow(/name/);
  });

  it('refuses the former format', () => {
    expect(() =>
      parseDataIndex(withValue('format', 'shindo-est-data-1')),
    ).toThrow('the format is not shindo-est-data-2');
  });

  it.each([
    ['no list of models', withValue('models', undefined), 'models'],
    ['no model', withValue('models', []), 'models'],
    ['a model that is text', withValue('models', ['a.bin']), 'models[0]'],
    ['the same id twice', withModelValue('id', 'station-term'), 'models[1].id'],
    [
      'the id of a model read by hand',
      withModelValue('id', 'local'),
      'models[1].id',
    ],
    ['an id in upper case', withModelValue('id', 'Plain'), 'models[1].id'],
    ['an id with a colon', withModelValue('id', 'a:b'), 'models[1].id'],
    ['a path as a file', withModelValue('file', '../x.bin'), 'models[1].file'],
    ['no name', withModelValue('name', undefined), 'models[1].name'],
    ['no English name', withModelValue('name', {ja: 'x'}), 'models[1].name.en'],
    [
      'an empty English name',
      withModelValue('name', {ja: 'x', en: ''}),
      'models[1].name.en',
    ],
    [
      'no Japanese name',
      withModelValue('name', {en: 'x'}),
      'models[1].name.ja',
    ],
    ['shown as text', withModelValue('shown', 'false'), 'models[1].shown'],
    [
      'no model shown',
      withValue('models', [noArvModel]),
      'models has no model that is shown',
    ],
  ])('refuses %s', (_, text, field) => {
    expect(() => parseDataIndex(text)).toThrow(field);
  });

  it.each(['2026-13-01', '2026-02-30', '2026-1-1', '20261201', 1])(
    'refuses the station list date %j',
    date => {
      expect(() => parseDataIndex(withValue('stationListDate', date))).toThrow(
        /date/,
      );
    },
  );

  it('refuses an index with no quakes', () => {
    expect(() => parseDataIndex(withValue('quakes', []))).toThrow(/quake/);
  });

  it('refuses a missing value or a value of another type', () => {
    const noStations: Partial<DataIndex> = {...valid};
    delete noStations.stations;
    expect(() => parseDataIndex(JSON.stringify(noStations))).toThrow(
      /stations/,
    );
    expect(() => parseDataIndex(withValue('quakes', 'quake-1.json'))).toThrow(
      /quakes/,
    );
    expect(() => parseDataIndex('[]')).toThrow();
    expect(() => parseDataIndex('not JSON')).toThrow();
  });
});

describe('loadDataIndex', () => {
  it('reads the index from data/index.json', async () => {
    const urls: string[] = [];
    const index = await loadDataIndex(async url => {
      urls.push(url);
      return new Response(JSON.stringify(valid));
    });
    expect(index).toEqual(valid);
    expect(urls).toEqual(['data/index.json']);
  });

  it('returns null when there is no index', async () => {
    expect(
      await loadDataIndex(async () => new Response('', {status: 404})),
    ).toBeNull();
  });

  it('throws on a server error', async () => {
    await expect(
      loadDataIndex(async () => new Response('', {status: 500})),
    ).rejects.toThrow(/500/);
  });

  it('throws on an index that is not valid', async () => {
    await expect(
      loadDataIndex(async () => new Response('<!doctype html>')),
    ).rejects.toThrow();
  });
});

describe('fetchDataFile', () => {
  it('returns the file from the data directory with its name', async () => {
    const urls: string[] = [];
    const file = await fetchDataFile(async url => {
      urls.push(url);
      return new Response('content');
    }, 'code_p.dat');
    expect(urls).toEqual(['data/code_p.dat']);
    expect(file.name).toBe('code_p.dat');
    expect(await file.text()).toBe('content');
  });

  it('throws with the status of a failed request', async () => {
    await expect(
      fetchDataFile(async () => new Response('', {status: 404}), 'model.bin'),
    ).rejects.toThrow(/404/);
  });
});

describe('the fetchers', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  /** Returns the init that a fetcher passes to fetch. */
  async function initOf(fetcher: Fetcher): Promise<RequestInit | undefined> {
    const fetchSpy = vi.fn<typeof fetch>(async () => new Response(''));
    vi.stubGlobal('fetch', fetchSpy);
    await fetcher('data/index.json');
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    return fetchSpy.mock.calls[0][1];
  }

  it('asks for JSON only from the same origin for the index', async () => {
    const init = await initOf(indexFetcher);
    expect(init?.mode).toBe('same-origin');
    expect(init?.headers).toEqual({Accept: 'application/json'});
  });

  it('has the server confirm a cached index before it is used', async () => {
    expect((await initOf(indexFetcher))?.cache).toBe('no-cache');
  });

  it('fetches data files from the same origin only', async () => {
    expect((await initOf(dataFetcher))?.mode).toBe('same-origin');
  });
});

describe('AutoLoad', () => {
  it('does not apply a late automatic load to a field chosen by hand', () => {
    const auto = new AutoLoad();
    auto.markManual('model');
    expect(auto.shouldApply('model')).toBe(false);
    expect(auto.shouldApply('station')).toBe(true);
  });

  it('applies to every field before a choice by hand', () => {
    const auto = new AutoLoad();
    for (const field of ['model', 'arv', 'station', 'quake'] as const) {
      expect(auto.shouldApply(field)).toBe(true);
    }
  });
});
