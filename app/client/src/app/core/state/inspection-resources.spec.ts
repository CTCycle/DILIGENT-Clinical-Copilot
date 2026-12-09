// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { describe, expect, it } from 'vitest';

import { InspectionDetailResource } from './inspection-detail-resource';
import { InspectionPagedResource, InspectionPagedResponse } from './inspection-paged-resource';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((next) => { resolve = next; });
  return { promise, resolve };
}

describe('InspectionDetailResource', () => {
  it('does not reopen after it was closed while the request was still running', async () => {
    const resource = new InspectionDetailResource<string>();
    const response = deferred<string>();
    const loading = resource.load(() => response.promise, 'failed');
    resource.close();
    response.resolve('late detail');
    await loading;
    expect(resource.data()).toBeNull();
    expect(resource.loading()).toBe(false);
  });

  it('shows the newest request when responses arrive out of order', async () => {
    const resource = new InspectionDetailResource<string>();
    const first = deferred<string>();
    const second = deferred<string>();
    const firstLoad = resource.load(() => first.promise, 'failed');
    const secondLoad = resource.load(() => second.promise, 'failed');
    second.resolve('second');
    await secondLoad;
    first.resolve('first');
    await firstLoad;
    expect(resource.data()).toBe('second');
  });
});

describe('InspectionPagedResource', () => {
  it('keeps the rows of the newest search when an older one answers last', async () => {
    const pending = new Map<string, ReturnType<typeof deferred<InspectionPagedResponse<string>>>>();
    const resource = new InspectionPagedResource<string>(({ search }) => {
      const request = deferred<InspectionPagedResponse<string>>();
      pending.set(search, request);
      return request.promise;
    }, 'failed');

    const older = resource.updateSearch('ab');
    const newer = resource.updateSearch('abc');
    pending.get('abc')!.resolve({ items: ['abc-row'], total: 1 });
    await newer;
    pending.get('ab')!.resolve({ items: ['ab-row-1', 'ab-row-2'], total: 2 });
    await older;

    expect(resource.items()).toEqual(['abc-row']);
    expect(resource.loading()).toBe(false);
  });
});
