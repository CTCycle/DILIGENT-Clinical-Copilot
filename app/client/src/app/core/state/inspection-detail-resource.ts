// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { signal } from '@angular/core';

export class InspectionDetailResource<TData> {
  readonly data = signal<TData | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);

  /** Bumped by every load and by close, so a response that arrives late is dropped. */
  private generation = 0;

  async load(request: () => Promise<TData>, fallbackErrorMessage: string): Promise<void> {
    const generation = ++this.generation;
    this.loading.set(true);
    this.error.set(null);
    this.data.set(null);
    try {
      const payload = await request();
      if (generation === this.generation) this.data.set(payload);
    } catch (error) {
      if (generation === this.generation) {
        this.error.set(error instanceof Error ? error.message : fallbackErrorMessage);
      }
    } finally {
      if (generation === this.generation) this.loading.set(false);
    }
  }

  close(): void {
    this.generation += 1;
    this.data.set(null);
    this.error.set(null);
    this.loading.set(false);
  }
}
