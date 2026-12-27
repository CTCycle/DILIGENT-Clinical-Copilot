// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { InspectionRagVectorStoreSummary } from '../models/inspection-types';
import { formatAppDateTime } from './date-formatting';
import { MessageKey } from '../i18n/i18n';

export type InspectionViewId =
  | 'rxnav'
  | 'livertox'
  | 'terminology'
  | 'dilirank'
  | 'rag';

export type InspectionViewOption = {
  id: InspectionViewId;
  label: MessageKey;
  iconPath: string;
  group: MessageKey;
};

export function inspectionTabId(view: InspectionViewId): string {
  return `inspection-tab-${view}`;
}

export function formatInspectionDateTime(value: string | null): string {
  return formatAppDateTime(value);
}

export function resolveRagDocumentsPath(
  vectorStore: InspectionRagVectorStoreSummary | null,
): string {
  return vectorStore?.source_documents_path.trim() ?? '';
}
