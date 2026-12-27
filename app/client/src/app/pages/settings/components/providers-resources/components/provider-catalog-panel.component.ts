// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, computed, input, output } from '@angular/core';
import { FormsModule } from '@angular/forms';

import { CatalogProvider } from '../../../../../core/models/types';
import { MODEL_FILTERS } from '../model-catalog';
import { ModelFilterKey } from '../model-config.types';
import { TranslatePipe } from '../../../../../core/i18n/translate.pipe';

/**
 * Provider catalog shell: heading, search, catalog source select, refresh, local filters,
 * catalog status notes and footer. The model table is projected by the host.
 */
@Component({
  selector: 'app-provider-catalog-panel',
  standalone: true,
  imports: [FormsModule, TranslatePipe],
  templateUrl: './provider-catalog-panel.component.html',
  styleUrl: './provider-catalog-panel.component.scss',
})
export class ProviderCatalogPanelComponent {
  /** Whole panel is dimmed/aria-disabled (saving or loading). */
  readonly disabled = input(false);
  /** Provider select and refresh are disabled (saving, loading or catalog request in flight). */
  readonly actionsDisabled = input(false);
  readonly searchQuery = input('');
  /** Selected catalog: `ollama` for the local catalog or a cloud provider id. */
  readonly source = input<CatalogProvider>('ollama');
  readonly sourceOptions = input<readonly { value: CatalogProvider; label: string }[]>([]);
  readonly activeFilters = input.required<Record<ModelFilterKey, boolean>>();
  readonly localCatalogStatus = input('not_loaded');
  readonly localCatalogMessage = input<string | null>(null);
  readonly cloudCatalogStatus = input<string | null>(null);
  readonly cloudCatalogMessage = input('');
  readonly rangeStart = input(0);
  readonly rangeEnd = input(0);
  readonly totalCount = input(0);

  readonly searchQueryChange = output<string>();
  readonly sourceChange = output<CatalogProvider>();
  readonly refreshRequested = output<void>();
  readonly filterToggled = output<ModelFilterKey>();
  readonly filtersCleared = output<void>();

  readonly useCloud = computed(() => this.source() !== 'ollama');
  readonly filters = MODEL_FILTERS;
  readonly noFilterActive = computed(() =>
    this.filters.every((filter) => !this.activeFilters()[filter.key]),
  );
}
