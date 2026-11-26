// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

export const DEFAULT_CLINICAL_SESSION_METADATA_TEXT = '{\n  "documents": [],\n  "images": []\n}';

// Run provenance recorded by the server; it is not user-editable metadata.
const RUN_PROVENANCE_KEYS = new Set(['evidence_sources', 'agent']);

export function normalizeClinicalSessionMetadata(
  metadata: Record<string, unknown>,
): Record<string, unknown> {
  const editable = Object.fromEntries(
    Object.entries(metadata).filter(([key]) => !RUN_PROVENANCE_KEYS.has(key)),
  );
  return {
    ...editable,
    documents: Array.isArray(metadata['documents']) ? metadata['documents'] : [],
    images: Array.isArray(metadata['images']) ? metadata['images'] : [],
    manual_metadata:
      metadata['manual_metadata']
      && typeof metadata['manual_metadata'] === 'object'
      && !Array.isArray(metadata['manual_metadata'])
        ? metadata['manual_metadata']
        : {},
  };
}
