# Copyright © 2023–2025 Thomas Virdis
# Licensed under the GNU General Public License, version 3 or later.

from __future__ import annotations


from sqlalchemy import Select, select

from repositories.schemas.security import AccessKey

AccessKeyTable = type[AccessKey]


###############################################################################
class AccessKeyRepositoryQueries:

    # -------------------------------------------------------------------------
    @staticmethod
    def list_for_provider(
        table: AccessKeyTable, provider: str
    ) -> Select[tuple[AccessKey]]:
        return (
            select(table)
            .where(table.provider == provider)
            .order_by(table.is_active.desc(), table.created_at.desc(), table.id.desc())
        )


    # -------------------------------------------------------------------------
    @staticmethod
    def active_for_provider(
        table: AccessKeyTable, provider: str
    ) -> Select[tuple[AccessKey]]:
        return (
            select(table)
            .where(
                table.provider == provider,
                table.is_active.is_(True),
            )
            .order_by(table.updated_at.desc(), table.id.desc())
        )
