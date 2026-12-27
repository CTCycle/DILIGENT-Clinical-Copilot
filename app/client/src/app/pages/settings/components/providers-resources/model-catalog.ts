// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { LocalModelCard } from '../../../../core/models/types';
import { ModelFilterKey } from './model-config.types';
import { MessageKey } from '../../../../core/i18n/i18n';

export type ModelFilterOption = {
  key: ModelFilterKey;
  label: MessageKey;
};

export const MODEL_FILTERS: readonly ModelFilterOption[] = [
  { key: 'installed', label: 'settings.installedInOllama' },
  { key: 'missing', label: 'settings.notInstalledFilter' },
  { key: 'small', label: 'settings.upTo8b' },
  { key: 'large', label: 'settings.above8b' },
  { key: 'quantized', label: 'settings.quantizedQ' },
];

export function parseModelSizeInBillions(name: string): number | null {
  const match = name.match(/:(\d+(?:\.\d+)?)([mb])$/i);
  if (!match) {
    return null;
  }
  const value = Number.parseFloat(match[1]);
  if (!Number.isFinite(value)) {
    return null;
  }
  return match[2].toLowerCase() === 'm' ? value / 1000 : value;
}
export function isSmallModel(model: LocalModelCard): boolean {
  const size = parseModelSizeInBillions(model.name);
  return size !== null && size <= 8;
}
export function isLargeModel(model: LocalModelCard): boolean {
  const size = parseModelSizeInBillions(model.name);
  return size !== null && size > 8;
}

export function isQuantizedModel(model: LocalModelCard): boolean {
  return /(?:^|[-_:])q\d/i.test(model.name);
}

export function modelMatchesFilters(
  model: LocalModelCard,
  query: string,
  filters: Record<ModelFilterKey, boolean>,
): boolean {
  const haystack = `${model.name} ${model.family} ${model.description}`.toLowerCase();
  if (query && !haystack.includes(query)) return false;
  if (filters.installed && !model.available_in_ollama) return false;
  if (filters.missing && model.available_in_ollama) return false;
  if (filters.small && !isSmallModel(model)) return false;
  if (filters.large && !isLargeModel(model)) return false;
  if (filters.quantized && !isQuantizedModel(model)) return false;
  return true;
}
