# TypeScript Rules
Last updated: 2026-12-27

## Type Safety And Contracts
- Keep strict typing and avoid `any` for untrusted inputs.
- Centralize shared API contracts in `app/client/src/app/core/models/types.ts`.
- Normalize backend payloads before rendering.

## Frontend Architecture
- Keep HTTP transport and error normalization in `app/client/src/app/core/services/http-api.ts`.
- Keep domain API calls in `app/client/src/app/core/services/*-api.ts`.
- Keep page orchestration in `app/client/src/app/pages/*`.
- Keep reusable UI controls in `app/client/src/app/components/*`.
- Keep shared app state in `app/client/src/app/core/state/app-state.service.ts`.
- Prefer Angular `signal` and `computed` state for page-local view state and update signals immutably. Current model-configuration and access-key components use this pattern, including sequence guards so stale provider responses cannot overwrite the active selection.
- Keep reusable clinical-session preview logic in focused components rather than expanding the page component with unrelated rendering state.

## Interface Text
- Interface text lives in `app/client/src/app/core/i18n/messages.en.ts` and `messages.it.ts`. The Italian catalog is typed by the English keys, so a missing translation fails the build.
- Use `{{ 'area.key' | t }}` in templates and `t('area.key', { name })` in TypeScript. Format dates and numbers with `locale()`.
- Call `t()` when the text is displayed. Module-level maps and field definitions hold a `MessageKey`; a stored translation keeps the language it was created in.
- Write whole sentences with `{name}` placeholders and separate singular and plural keys. Do not join translated fragments.
- Never branch on translated text. Compare the underlying state or value.
- Messages passed to `http-api.ts` errors must pass its safe-message filter in both languages and keep the `[ERROR]` prefix.

## Interaction And UX Behavior
- Preserve deterministic job state transitions:
  - `pending`
  - `running`
  - `completed`
  - `failed`
  - `cancelled`
- Disable conflicting actions during active operations.
- Preserve keyboard accessibility and ARIA semantics.

## Tooling And Verification
- Use project scripts in `app/client/package.json`.
- Run frontend build validation after frontend code changes:

```powershell
npm run build
```
