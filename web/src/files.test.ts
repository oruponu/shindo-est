// Copyright 2026 oruponu
// SPDX-License-Identifier: MIT

import {readFileSync} from 'node:fs';
import {describe, expect, it} from 'vitest';

import {fieldOf, placementsOf} from './files';

/** Returns a fixture of the web package as a File with the same name. */
function fixture(name: string): File {
  const path = new URL(`../fixtures/${name}`, import.meta.url);
  return new File([readFileSync(path)], name);
}

describe('fieldOf', () => {
  it('places each fixture in its field', async () => {
    expect(await fieldOf(fixture('arv.csv'))).toBe('arv');
    expect(await fieldOf(fixture('code_p.dat'))).toBe('station');
    expect(await fieldOf(fixture('quake-fixture.json'))).toBe('quake');
  });

  it('places a .bin file in the model field without reading it', async () => {
    const file = new File([new Uint8Array([0xff, 0xfe, 0x00])], 'MODEL.BIN');
    expect(await fieldOf(file)).toBe('model');
  });

  it('finds an ARV table and a quake file by their content', async () => {
    const arv = new File(['number,cabinet_office,jshis\r\n'], 'renamed.txt');
    const quake = new File(['{"format": "shindo-est-quake-1"}'], 'quake');
    expect(await fieldOf(arv)).toBe('arv');
    expect(await fieldOf(quake)).toBe('quake');
  });

  it('places no other file', async () => {
    const files = [
      new File(['number,cabinet_office\n'], 'arv.csv'),
      new File(['{"format": "x"}'], 'other.json'),
      new File(['[1, 2]'], 'list.json'),
      new File(['not json'], 'notes.json'),
      new File([''], 'empty.csv'),
    ];
    for (const file of files) {
      expect(await fieldOf(file)).toBeNull();
    }
  });
});

/** A file that cannot be read, as when its drive is removed. */
class GoneFile extends File {
  override text(): Promise<string> {
    return Promise.reject(new Error('the file is gone'));
  }

  override slice(): Blob {
    return this;
  }
}

/** A file that fails when read whole, which shows that only a part is read. */
class LargeFile extends File {
  override text(): Promise<string> {
    return Promise.reject(new Error('the whole file was read'));
  }
}

describe('fieldOf with a large file', () => {
  it('places a file that is not JSON without reading all of it', async () => {
    const file = new LargeFile(['PK\x03\x04', 'x'.repeat(4096)], 'big.zip');
    expect(await fieldOf(file)).toBeNull();
  });
});

describe('placementsOf', () => {
  it('places the other files when one cannot be read', async () => {
    const files = [
      new GoneFile([''], 'arv.csv'),
      new File(['number,cabinet_office,jshis\n'], 'arv.csv'),
      new File(['notes'], 'notes.txt'),
    ];
    expect(await placementsOf(files)).toEqual([
      {unread: 'the file is gone'},
      'arv',
      null,
    ]);
  });

  it('reports a file that starts as JSON but cannot be read whole', async () => {
    const file = new LargeFile(['{"format": "shindo-est-quake-1"}'], 'q.json');
    expect(await placementsOf([file])).toEqual([
      {unread: 'the whole file was read'},
    ]);
  });
});
