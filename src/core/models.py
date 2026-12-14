"""Pydantic schemas decoupling Stonefish from raw upstream ArknightsGamedata formats."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from src.operators.combat import DamageType

ProfessionType = Literal[
    "PIONEER",
    "WARRIOR",
    "TANK",
    "SNIPER",
    "CASTER",
    "MEDIC",
    "SUPPORT",
    "SPECIAL",
]

PositionType = Literal["MELEE", "RANGED"]
TokenKind = Literal["COMBAT_SUMMON", "TRAP", "SUPPORT_DEVICE"]


class TokenSummary(BaseModel):
    """Parsed max-level stats for an operator's summon, trap, or support device (`token_*`)."""

    model_config = ConfigDict(extra="forbid")

    token_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    kind: TokenKind = "SUPPORT_DEVICE"
    position: str = Field(default="MELEE")
    damage_type: DamageType = Field(default="PHYSICAL")
    max_hp: int = Field(default=0, ge=0)
    atk: int = Field(default=0, ge=0)
    defense: int = Field(default=0, ge=0)
    magic_resistance: float = Field(default=0.0, ge=0.0, le=100.0)
    cost: int = Field(default=0, ge=0)
    block_cnt: int = Field(default=0, ge=0)
    base_attack_time: float = Field(default=1.0, gt=0.0)
    respawn_time: int = Field(default=0, ge=0)
    taunt_level: int = Field(default=0)
    range_id: str | None = None
    range_tiles: int = Field(default=0, ge=0)
    is_aoe: bool = Field(default=False)
    is_invulnerable: bool = Field(default=False)
    can_attack: bool = Field(default=False)
    dps_raw: float = Field(default=0.0, ge=0.0)
    description: str = Field(default="")


class ModuleSummary(BaseModel):
    """Summary of an operator's unlockable (ADVANCED) modules."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(default=0, ge=0)
    equip_ids: list[str] = Field(default_factory=list)
    names: list[str] = Field(default_factory=list)
    type_names: list[str] = Field(default_factory=list)
    best_hp_bonus: float = Field(default=0.0)
    best_atk_bonus: float = Field(default=0.0)
    best_def_bonus: float = Field(default=0.0)
    best_res_bonus: float = Field(default=0.0)
    best_aspd_bonus: float = Field(default=0.0)


class SkillModifiers(BaseModel):
    """Parsed stat and combat modifiers active while a skill is triggered."""

    model_config = ConfigDict(extra="forbid")

    atk_pct: float = Field(default=0.0)
    atk_scale: float = Field(default=1.0, gt=0.0)
    hit_count: int = Field(default=1, ge=1, le=20)
    hp_pct: float = Field(default=0.0)
    hp_flat: float = Field(default=0.0)
    def_pct: float = Field(default=0.0)
    def_flat: float = Field(default=0.0)
    res_pct: float = Field(default=0.0)
    res_flat: float = Field(default=0.0)
    aspd_flat: float = Field(default=0.0)
    bat_delta: float = Field(default=0.0)
    bat_multiplier: float = Field(default=1.0, gt=0.0)
    block_delta: int = Field(default=0)
    max_targets: int = Field(default=1, ge=1, le=20)
    range_forward_extend: int = Field(default=0, ge=0)
    enemy_def_shred_flat: float = Field(default=0.0, ge=0.0)
    enemy_def_shred_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    enemy_res_shred_flat: float = Field(default=0.0, ge=0.0)
    enemy_res_shred_pct: float = Field(default=0.0, ge=0.0, le=1.0)
    damage_type_override: DamageType | None = None
    stops_attacking: bool = Field(default=False)
    body_stops_drones_attack: bool = Field(default=False)
    extra_drones: int = Field(default=0, ge=0, le=10)
    aoe_all_in_range: bool = Field(default=False)
    aoe_all_blocked: bool = Field(default=False)
    trait_up: float = Field(default=1.0, gt=0.0)
    zone_dps_atk_ratio: float = Field(default=0.0, ge=0.0)
    end_burst_atk_scale: float = Field(default=0.0, ge=0.0)
    ramp_avg_factor: float = Field(default=1.0, gt=0.0, le=1.0)
    ep_damage_ratio: float = Field(default=0.0, ge=0.0)


class SkillSummary(BaseModel):
    """Parsed max-level (typically M3) summary of a single operator skill."""

    model_config = ConfigDict(extra="forbid")

    slot: int = Field(ge=1, le=4)
    skill_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    max_level: int = Field(ge=1, le=10)
    skill_type: str = Field(default="MANUAL")  # AUTO / MANUAL / PASSIVE
    sp_type: str = Field(default="INCREASE_WITH_TIME")
    sp_cost: int = Field(default=0, ge=0)
    init_sp: int = Field(default=0, ge=0)
    max_charge: int = Field(default=1, ge=1)
    duration: float = Field(default=0.0)  # -1 = infinite, 0 = instant, >0 = timed
    is_ammo: bool = Field(default=False)
    ammo_count: int = Field(default=0, ge=0)
    is_infinite: bool = Field(default=False)
    is_instant: bool = Field(default=False)
    range_id: str | None = None
    range_tiles: int = Field(default=0, ge=0)
    override_token_id: str | None = None
    description: str = Field(default="")
    blackboard: dict[str, float] = Field(default_factory=dict)
    modifiers: SkillModifiers = Field(default_factory=SkillModifiers)


class TalentSummary(BaseModel):
    """Max-promotion talent description & numeric blackboard for an operator."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(default="")
    blackboard: dict[str, float] = Field(default_factory=dict)


class PotentialSummary(BaseModel):
    """Single potential upgrade step (Pot 2..6)."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(ge=2, le=6)
    description: str = Field(default="")


class KitProfile(BaseModel):
    """Structured tactical kit vector features extracted from skills, talents, tags, and modules."""

    model_config = ConfigDict(extra="forbid")

    # Skill cycle & mechanics
    skill_count: float = Field(default=0.0, ge=0.0)
    talent_count: float = Field(default=0.0, ge=0.0)
    avg_sp_cost: float = Field(default=0.0, ge=0.0)
    min_sp_cost: float = Field(default=0.0, ge=0.0)
    max_init_sp_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    helidrop_time: float = Field(default=0.0, ge=0.0)
    best_uptime: float = Field(default=0.0, ge=0.0, le=1.0)
    max_duration: float = Field(default=0.0, ge=0.0)
    skill_range_expansion: float = Field(default=0.0, ge=0.0)
    max_atk_multiplier: float = Field(default=1.0, ge=0.0)
    max_target_count: float = Field(default=1.0, ge=1.0)
    peak_skill_dps: float = Field(default=0.0, ge=0.0)
    peak_skill_total_dps: float = Field(default=0.0, ge=0.0)

    has_manual_skill: float = Field(default=0.0, ge=0.0, le=1.0)
    has_auto_skill: float = Field(default=0.0, ge=0.0, le=1.0)
    has_passive_skill: float = Field(default=0.0, ge=0.0, le=1.0)
    has_infinite_skill: float = Field(default=0.0, ge=0.0, le=1.0)
    has_ammo_skill: float = Field(default=0.0, ge=0.0, le=1.0)
    has_multi_charge: float = Field(default=0.0, ge=0.0, le=1.0)
    has_attack_sp: float = Field(default=0.0, ge=0.0, le=1.0)
    has_defensive_sp: float = Field(default=0.0, ge=0.0, le=1.0)

    # Semantic tactical capability flags
    cap_arts_damage: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_true_damage: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_elemental: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_healing: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_aoe: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_crowd_control: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_slow: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_debuff: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_buff_support: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_dp_gen: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_fast_redeploy: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_shift: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_summon: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_stealth_reveal: float = Field(default=0.0, ge=0.0, le=1.0)
    cap_survivability_kit: float = Field(default=0.0, ge=0.0, le=1.0)
    module_count: float = Field(default=0.0, ge=0.0)


class OperatorPhaseSpec(BaseModel):
    """Linear stat range (level 1 -> max_level) for one promotion phase (E0, E1, or E2)."""

    model_config = ConfigDict(extra="forbid")

    phase: int = Field(ge=0, le=2)
    max_level: int = Field(ge=1, le=90)
    min_hp: int = Field(gt=0, le=20000)
    max_hp: int = Field(gt=0, le=20000)
    min_atk: int = Field(ge=0, le=10000)
    max_atk: int = Field(ge=0, le=10000)
    min_def: int = Field(ge=0, le=5000)
    max_def: int = Field(ge=0, le=5000)
    min_magic_resistance: float = Field(ge=0.0, le=100.0)
    max_magic_resistance: float = Field(ge=0.0, le=100.0)
    cost: int = Field(ge=0, le=100)
    block_cnt: int = Field(ge=0, le=10)
    attack_speed: float = Field(gt=0.0, le=500.0)
    base_attack_time: float = Field(gt=0.0, le=20.0)
    respawn_time: int = Field(ge=0, le=500)
    range_id: str | None = None
    range_tiles: int = Field(default=0, ge=0, le=100)
    range_max_forward: int = Field(default=0, ge=0, le=20)


class OperatorStats(BaseModel):
    """Normalized max-promotion / max-level operator record with strict range checks."""

    model_config = ConfigDict(extra="forbid")

    # Identity & classification
    char_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    appellation: str = Field(default="")
    rarity: int = Field(ge=1, le=6)
    profession: ProfessionType
    sub_profession_id: str = Field(min_length=1)
    sub_profession_name: str = Field(default="")
    position: PositionType
    nation_id: str = Field(default="")
    group_id: str = Field(default="")
    team_id: str = Field(default="")
    tags: list[str] = Field(default_factory=list)

    # Max phase / max level info
    max_phase: int = Field(ge=0, le=2)
    max_level: int = Field(ge=1, le=90)

    # Base stats at max phase & max level (before trust bonus)
    max_hp: int = Field(gt=0, le=20000)
    atk: int = Field(ge=0, le=10000)
    defense: int = Field(ge=0, le=5000)
    magic_resistance: float = Field(ge=0.0, le=100.0)
    cost: int = Field(ge=0, le=100)
    block_cnt: int = Field(ge=0, le=10)
    attack_speed: float = Field(gt=0.0, le=500.0)
    base_attack_time: float = Field(gt=0.0, le=20.0)
    respawn_time: int = Field(ge=0, le=500)
    taunt_level: int = Field(default=0, ge=-5, le=5)
    basic_damage_type: DamageType = Field(default="PHYSICAL")

    # Trust (100% favor) bonuses
    favor_max_hp: int = Field(default=0, ge=0, le=5000)
    favor_atk: int = Field(default=0, ge=0, le=2000)
    favor_def: int = Field(default=0, ge=0, le=1000)
    favor_magic_resistance: float = Field(default=0.0, ge=0.0, le=100.0)

    # Range geometry at max phase
    range_id: str | None = None
    range_tiles: int = Field(default=0, ge=0, le=100)
    range_max_forward: int = Field(default=0, ge=0, le=20)
    range_lateral_width: int = Field(default=0, ge=0, le=10)
    range_back_reach: int = Field(default=0, ge=0, le=10)
    range_has_blind_spot: float = Field(default=0.0, ge=0.0, le=1.0)

    # Module summary
    modules: ModuleSummary = Field(default_factory=ModuleSummary)

    # Detailed kit info: trait, skills, talents, potentials, tokens, and structured kit profile
    trait_description: str = Field(default="")
    trait_blackboard: dict[str, float] = Field(default_factory=dict)
    tokens: list[TokenSummary] = Field(default_factory=list)
    skills: list[SkillSummary] = Field(default_factory=list)
    talents: list[TalentSummary] = Field(default_factory=list)
    potentials: list[PotentialSummary] = Field(default_factory=list)
    kit: KitProfile = Field(default_factory=KitProfile)

    # All promotion phases (E0..max_phase) for level x trust surface calculations
    phases: list[OperatorPhaseSpec] = Field(default_factory=list)

    def get_feature_value(self, feature_name: str) -> float:
        """Resolve a numeric feature from top-level OperatorStats or `kit.<field>`."""
        if feature_name.startswith("kit."):
            return float(getattr(self.kit, feature_name[4:]))
        return float(getattr(self, feature_name))

    def token_for_skill(self, skill_slot: int) -> TokenSummary | None:
        """Return the summon/trap/device active for the given equipped skill slot, if any."""
        if not self.tokens:
            return None
        by_id = {t.token_id: t for t in self.tokens}

        # 1. Explicit skill-specific overrideTokenKey takes precedence (e.g. Ling S1/S2/S3, Wis'adel S3)
        if skill_slot > 0:
            for s in self.skills:
                if s.slot == skill_slot and s.override_token_id:
                    return by_id.get(s.override_token_id)

        # 2. Otherwise fall back to a permanent/talent-linked token NOT exclusively bound to another skill
        skill_bound_ids = {s.override_token_id for s in self.skills if s.override_token_id}
        for tok in self.tokens:
            if tok.token_id not in skill_bound_ids:
                return tok
        return None

    def get_phase_spec(self, phase: int) -> OperatorPhaseSpec:
        for spec in self.phases:
            if spec.phase == phase:
                return spec
        raise ValueError(
            f"{self.char_id} ({self.name}) does not have promotion phase E{phase} "
            f"(available: {[p.phase for p in self.phases]})"
        )

    def stats_at(self, phase: int, level: int, trust: int) -> dict[str, float]:
        """Compute exact interpolated combat/deployment stats at (phase, level, trust 0..100)."""
        spec = self.get_phase_spec(phase)
        clamped_lvl = max(1, min(spec.max_level, int(level)))
        clamped_trust = max(0, min(100, int(trust)))
        t = 0.0 if spec.max_level <= 1 else (clamped_lvl - 1) / (spec.max_level - 1)
        u = clamped_trust / 100.0

        hp = spec.min_hp + t * (spec.max_hp - spec.min_hp) + u * self.favor_max_hp
        atk = spec.min_atk + t * (spec.max_atk - spec.min_atk) + u * self.favor_atk
        defense = spec.min_def + t * (spec.max_def - spec.min_def) + u * self.favor_def
        magic_res = (
            spec.min_magic_resistance
            + t * (spec.max_magic_resistance - spec.min_magic_resistance)
            + u * self.favor_magic_resistance
        )
        dps_raw = (atk * (spec.attack_speed / 100.0)) / spec.base_attack_time

        return {
            "hp": round(hp, 2),
            "atk": round(atk, 2),
            "defense": round(defense, 2),
            "magic_resistance": round(magic_res, 2),
            "dps_raw": round(dps_raw, 2),
            "cost": float(spec.cost),
            "block_cnt": float(spec.block_cnt),
            "base_attack_time": float(spec.base_attack_time),
            "respawn_time": float(spec.respawn_time),
            "range_tiles": float(spec.range_tiles),
            "range_max_forward": float(spec.range_max_forward),
            "is_ranged": self.is_ranged,
        }

    @model_validator(mode="before")
    @classmethod
    def _strip_serialized_computed_fields(cls, data: object) -> object:
        if isinstance(data, dict):
            computed_keys = set(cls.model_computed_fields.keys())
            if computed_keys.intersection(data.keys()):
                return {k: v for k, v in data.items() if k not in computed_keys}
        return data

    @computed_field
    @property
    def effective_hp(self) -> int:
        return self.max_hp + self.favor_max_hp

    @computed_field
    @property
    def effective_atk(self) -> int:
        return self.atk + self.favor_atk

    @computed_field
    @property
    def effective_def(self) -> int:
        return self.defense + self.favor_def

    @computed_field
    @property
    def effective_magic_resistance(self) -> float:
        return self.magic_resistance + self.favor_magic_resistance

    @computed_field
    @property
    def dps_raw(self) -> float:
        return round(
            (self.effective_atk * (self.attack_speed / 100.0)) / self.base_attack_time,
            4,
        )

    @computed_field
    @property
    def is_ranged(self) -> float:
        return 1.0 if self.position == "RANGED" else 0.0

    @computed_field
    @property
    def is_arts_basic(self) -> float:
        return 1.0 if self.basic_damage_type == "ARTS" else 0.0

    @computed_field
    @property
    def is_heal_basic(self) -> float:
        return 1.0 if self.basic_damage_type == "HEAL" else 0.0

    @computed_field
    @property
    def dps_per_cost(self) -> float:
        return round(self.dps_raw / max(1, self.cost), 3)

    @computed_field
    @property
    def hp_per_cost(self) -> float:
        return round(self.effective_hp / max(1, self.cost), 2)

    @model_validator(mode="after")
    def validate_cross_fields(self) -> OperatorStats:
        if self.effective_magic_resistance > 100.0:
            raise ValueError(
                f"{self.char_id}: effective_magic_resistance exceeds 100 "
                f"({self.effective_magic_resistance})"
            )
        return self


class OperatorLookupError(LookupError):
    """Raised when an operator or loadout query cannot be uniquely resolved."""

    def __init__(self, message: str, candidates: list[OperatorStats] | None = None):
        super().__init__(message)
        self.candidates = candidates or []


class ArtifactMetadata(BaseModel):
    """Metadata describing the generated vector artifacts and source commit."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    repo: str
    branch: str
    server: str
    commit_sha: str
    committed_at: str
    operator_count: int = Field(ge=1)
    loadout_count: int = Field(default=0, ge=0)
    stat_groups: dict[str, list[str]]
    log_features: list[str]
    group_weights: dict[str, float]
    numeric_features: list[str]
    categorical_features: list[str]
    total_dimensions: int = Field(ge=1)
