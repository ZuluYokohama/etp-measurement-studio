"""FLOWCAL-style hierarchical balance group configuration editor with immutable revision log."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

VALID_ROLES = ("receipt", "delivery", "inventory_open", "inventory_close", "check")
ROLE_CONVENTION_SIGN = {
    "receipt": -1,
    "inventory_open": -1,
    "delivery": 1,
    "inventory_close": 1,
    "check": 0,
}


def _digest(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class BalanceAsset:
    """Single measurement asset (meter, tank, or truck bay) assigned to a FLOWCAL balance group."""

    asset_id: str
    name: str
    system_id: str
    facility_id: str
    role: str
    commodity_group: str
    meter_type: str
    paired_check_id: str | None = None
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.asset_id, str) or not self.asset_id.strip():
            raise ValueError("asset_id must be non-empty")
        if not isinstance(self.system_id, str) or not self.system_id.strip():
            raise ValueError("system_id must be non-empty")
        if self.role not in VALID_ROLES:
            raise ValueError(f"role {self.role!r} must be one of {VALID_ROLES}")


@dataclass(frozen=True)
class BalanceGroupConfig:
    """Hierarchical FLOWCAL balance group configuration with tolerance and assigned assets."""

    system_id: str
    name: str
    region: str
    commodity_group: str
    tolerance_pct: float
    parent_system_id: str | None
    assets: tuple[BalanceAsset, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.system_id, str) or not self.system_id.strip():
            raise ValueError("system_id must be non-empty")
        if (
            isinstance(self.tolerance_pct, bool)
            or not isinstance(self.tolerance_pct, (int, float))
            or not math.isfinite(float(self.tolerance_pct))
            or float(self.tolerance_pct) <= 0.0
        ):
            raise ValueError("tolerance_pct must be a finite strictly positive number")
        seen_ids: set[str] = set()
        for asset in self.assets:
            if asset.asset_id in seen_ids:
                raise ValueError(f"duplicate asset_id {asset.asset_id!r} in system {self.system_id!r}")
            seen_ids.add(asset.asset_id)

    def signed_roles(self) -> dict[str, int]:
        """Return `{asset_id: sign}` mapping (+1 delivery/close, -1 receipt/open, 0 check) for active assets."""
        return {a.asset_id: ROLE_CONVENTION_SIGN[a.role] for a in self.assets if a.active}


@dataclass(frozen=True)
class BalanceConfigRevision:
    """Immutable audit revision record for a FLOWCAL balance configuration change."""

    revision: int
    timestamp_utc: str
    actor: str
    reason_code: str
    description: str
    asset_id: str | None
    system_id: str
    config_sha256: str


class BalanceConfigStore:
    """Editable FLOWCAL-class balance topology store with staleness tracking."""

    def __init__(self, groups: dict[str, BalanceGroupConfig]) -> None:
        self.groups: dict[str, BalanceGroupConfig] = dict(groups)
        self.revisions: list[BalanceConfigRevision] = []
        self.stale_systems: set[str] = set()
        for sid in sorted(self.groups):
            self.revisions.append(
                BalanceConfigRevision(
                    revision=len(self.revisions) + 1,
                    timestamp_utc="2026-11-27T00:00:00Z",
                    actor="system-bootstrap",
                    reason_code="INITIAL_CONFIG",
                    description=f"Bootstrap balance config for {sid}",
                    asset_id=None,
                    system_id=sid,
                    config_sha256=self.group_digest(sid),
                )
            )

    def group_digest(self, system_id: str) -> str:
        """Compute canonical SHA-256 digest of a balance group's current configuration."""
        return _digest(asdict(self.groups[system_id]))

    def _mark_stale_with_ancestors(self, system_id: str) -> None:
        """Mark `system_id` and its `parent_system_id` ancestor chain as stale."""
        cur: str | None = system_id
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            self.stale_systems.add(cur)
            grp = self.groups.get(cur)
            cur = grp.parent_system_id if grp is not None else None

    def update_asset_role(
        self,
        *,
        system_id: str,
        asset_id: str,
        new_role: str,
        actor: str,
        reason_code: str,
        description: str,
    ) -> BalanceConfigRevision:
        """Change an asset's balance role (e.g. fixing a delivery meter wired as receipt)."""
        if new_role not in VALID_ROLES:
            raise ValueError(f"invalid role {new_role!r}")
        if not all(isinstance(v, str) and v.strip() for v in (actor, reason_code, description)):
            raise ValueError("SOX-M01: actor, reason_code, and description are required for balance configuration edits")
        grp = self.groups[system_id]
        updated_assets: list[BalanceAsset] = []
        found = False
        for asset in grp.assets:
            if asset.asset_id == asset_id:
                found = True
                updated_assets.append(
                    BalanceAsset(
                        asset_id=asset.asset_id,
                        name=asset.name,
                        system_id=asset.system_id,
                        facility_id=asset.facility_id,
                        role=new_role,
                        commodity_group=asset.commodity_group,
                        meter_type=asset.meter_type,
                        paired_check_id=asset.paired_check_id,
                        active=asset.active,
                    )
                )
            else:
                updated_assets.append(asset)
        if not found:
            raise KeyError(f"asset {asset_id!r} not in system {system_id!r}")
        self.groups[system_id] = BalanceGroupConfig(
            system_id=grp.system_id,
            name=grp.name,
            region=grp.region,
            commodity_group=grp.commodity_group,
            tolerance_pct=grp.tolerance_pct,
            parent_system_id=grp.parent_system_id,
            assets=tuple(updated_assets),
        )
        self._mark_stale_with_ancestors(system_id)
        rev = BalanceConfigRevision(
            revision=len(self.revisions) + 1,
            timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            actor=actor,
            reason_code=reason_code,
            description=description,
            asset_id=asset_id,
            system_id=system_id,
            config_sha256=self.group_digest(system_id),
        )
        self.revisions.append(rev)
        return rev

    def move_asset_to_system(
        self,
        *,
        asset_id: str,
        from_system_id: str,
        to_system_id: str,
        actor: str,
        reason_code: str,
        description: str,
    ) -> BalanceConfigRevision:
        """Move an asset between two distinct balance groups, marking both groups and ancestors stale and recording dual revisions."""
        if not all(isinstance(v, str) and v.strip() for v in (actor, reason_code, description)):
            raise ValueError("SOX-M01: actor, reason_code, and description are required")
        if from_system_id == to_system_id:
            raise ValueError("from_system_id and to_system_id must be distinct")
        src = self.groups[from_system_id]
        dst = self.groups[to_system_id]
        target = None
        remaining = []
        for a in src.assets:
            if a.asset_id == asset_id:
                target = a
            else:
                remaining.append(a)
        if target is None:
            raise KeyError(f"asset {asset_id!r} not in {from_system_id!r}")
        if any(a.asset_id == asset_id for a in dst.assets):
            raise ValueError(f"asset {asset_id!r} already exists in {to_system_id!r}")
        moved = BalanceAsset(
            asset_id=target.asset_id,
            name=target.name,
            system_id=to_system_id,
            facility_id=target.facility_id,
            role=target.role,
            commodity_group=target.commodity_group,
            meter_type=target.meter_type,
            paired_check_id=target.paired_check_id,
            active=target.active,
        )
        self.groups[from_system_id] = BalanceGroupConfig(
            src.system_id, src.name, src.region, src.commodity_group, src.tolerance_pct, src.parent_system_id, tuple(remaining)
        )
        self.groups[to_system_id] = BalanceGroupConfig(
            dst.system_id, dst.name, dst.region, dst.commodity_group, dst.tolerance_pct, dst.parent_system_id, (*dst.assets, moved)
        )
        self._mark_stale_with_ancestors(from_system_id)
        self._mark_stale_with_ancestors(to_system_id)
        ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        rev_src = BalanceConfigRevision(
            revision=len(self.revisions) + 1,
            timestamp_utc=ts,
            actor=actor,
            reason_code=reason_code,
            description=f"{description} (removed from {from_system_id})",
            asset_id=asset_id,
            system_id=from_system_id,
            config_sha256=self.group_digest(from_system_id),
        )
        self.revisions.append(rev_src)
        rev_dst = BalanceConfigRevision(
            revision=len(self.revisions) + 1,
            timestamp_utc=ts,
            actor=actor,
            reason_code=reason_code,
            description=f"{description} (added to {to_system_id})",
            asset_id=asset_id,
            system_id=to_system_id,
            config_sha256=self.group_digest(to_system_id),
        )
        self.revisions.append(rev_dst)
        return rev_dst

    def clear_stale(self, system_id: str) -> None:
        """Clear the stale-rebalance marker for `system_id` after recomputing its period balance."""
        self.stale_systems.discard(system_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize stale systems, group topologies, and immutable revision history to a JSON-ready dict."""
        return {
            "stale_systems": sorted(self.stale_systems),
            "groups": {sid: asdict(grp) for sid, grp in sorted(self.groups.items())},
            "revisions": [asdict(r) for r in self.revisions],
        }


def default_etp_balance_store() -> BalanceConfigStore:
    """Construct representative Energy Transfer crude, Cushing hub, Mont Belvieu NGL, and refined groups."""
    permian = BalanceGroupConfig(
        system_id="SYS-PERMIAN-TRUNK",
        name="Permian Crude Trunkline",
        region="Permian & Cushing",
        commodity_group="crude_oil",
        tolerance_pct=0.25,
        parent_system_id=None,
        assets=(
            BalanceAsset("MTR-COR-101", "Pecos Custody Coriolis #1", "SYS-PERMIAN-TRUNK", "FAC-PECOS-GATH", "receipt", "crude_oil", "Coriolis", "MTR-USM-101C"),
            BalanceAsset("MTR-USM-101C", "Pecos Series Check USM", "SYS-PERMIAN-TRUNK", "FAC-PECOS-GATH", "check", "crude_oil", "ultrasonic", "MTR-COR-101"),
            BalanceAsset("MTR-PD-102", "Bone Spring Lease PD #2", "SYS-PERMIAN-TRUNK", "FAC-PECOS-GATH", "receipt", "crude_oil", "PD"),
            BalanceAsset("TRK-601", "Pecos LACT Truck Bay #1", "SYS-PERMIAN-TRUNK", "FAC-PECOS-GATH", "receipt", "crude_oil", "truck_scale"),
            BalanceAsset("LPK-301", "West Trunk Line Pack", "SYS-PERMIAN-TRUNK", "FAC-PECOS-GATH", "inventory_open", "crude_oil", "Coriolis"),
            BalanceAsset("TNK-401", "Cushing Tank 401 (Strapped)", "SYS-PERMIAN-TRUNK", "FAC-CUSHING-HUB", "inventory_close", "crude_oil", "tank_gauge"),
            BalanceAsset("MTR-TRB-201", "Cushing Custody Turbine #1", "SYS-PERMIAN-TRUNK", "FAC-CUSHING-HUB", "delivery", "crude_oil", "turbine"),
        ),
    )
    ngl = BalanceGroupConfig(
        system_id="SYS-MONT-BELVIEU-NGL",
        name="Lone Star Y-Grade NGL System",
        region="Mont Belvieu",
        commodity_group="ngl_y_grade",
        tolerance_pct=0.50,
        parent_system_id=None,
        assets=(
            BalanceAsset("NGL-IN-101", "Permian Y-Grade Inlet #1", "SYS-MONT-BELVIEU-NGL", "FAC-MB-FRAC", "receipt", "ngl_y_grade", "Coriolis"),
            BalanceAsset("CAV-501", "Mont Belvieu Brine Cavern 501", "SYS-MONT-BELVIEU-NGL", "FAC-MB-STORAGE", "inventory_close", "ngl_y_grade", "tank_gauge"),
            BalanceAsset("NGL-OUT-201", "Frac Complex Custody Delivery", "SYS-MONT-BELVIEU-NGL", "FAC-MB-FRAC", "delivery", "ngl_y_grade", "turbine"),
        ),
    )
    refined = BalanceGroupConfig(
        system_id="SYS-REFINED-LOOP",
        name="Gulf Refined Products Loop",
        region="Gulf Coast",
        commodity_group="jet_fuel",
        tolerance_pct=0.25,
        parent_system_id=None,
        assets=(
            BalanceAsset("MTR-COR-301", "Pasadena Jet-A Coriolis", "SYS-REFINED-LOOP", "FAC-PASADENA-RACK", "receipt", "jet_fuel", "Coriolis"),
            BalanceAsset("TNK-701", "Pasadena Product Tank 701", "SYS-REFINED-LOOP", "FAC-PASADENA-RACK", "inventory_close", "jet_fuel", "tank_gauge"),
            BalanceAsset("MTR-UL-302", "Pasadena Export Ultrasonic", "SYS-REFINED-LOOP", "FAC-PASADENA-RACK", "delivery", "jet_fuel", "ultrasonic"),
        ),
    )
    return BalanceConfigStore(
        {
            permian.system_id: permian,
            ngl.system_id: ngl,
            refined.system_id: refined,
        }
    )
