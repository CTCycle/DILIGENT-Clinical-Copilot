// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { MessageKey, t } from './i18n/i18n';
import { EvidenceSourceId } from "./models/types";

export type EvidenceSourceOption = {
  id: EvidenceSourceId;
  label: MessageKey;
  description: MessageKey;
};

export const EVIDENCE_SOURCE_OPTIONS: readonly EvidenceSourceOption[] = [
  {
    id: "livertox",
    label: 'common.liverTox',
    description: 'core.nihDrugLevelHepatotoxicityMonographsAnd',
  },
  {
    id: "dilirank",
    label: 'core.fdaDilirank20',
    description: 'core.fdaDrugLevelDiliConcernClassification',
  },
  {
    id: "documents",
    label: 'core.indexedDocuments',
    description: 'core.passagesRetrievedFromTheDocumentLibrary',
  },
];

export function evidenceSourceLabel(id: string): string {
  const label = EVIDENCE_SOURCE_OPTIONS.find((option) => option.id === id)?.label;
  return label ? t(label) : id;
}

export function describeEvidenceSources(sources: readonly string[]): string {
  return sources.length
    ? sources.map(evidenceSourceLabel).join(", ")
    : t('core.noneLlmKnowledgeOnly');
}
