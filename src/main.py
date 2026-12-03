"""Stonefish CLI - sync ArknightsGamedata, build grouped operator vectors, and query similarities.

Examples:
    python -m src.main sync --update-lock
    python -m src.main build
    python -m src.main similar 실버애쉬 --top-k 10
    python -m src.main similar 수르트 --mode offense --top-k 8
    python -m src.main similar 호시구마 --mode survivability --top-k 8
    python -m src.main compare 실버애쉬 수르트
    python -m src.main info
"""

from __future__ import annotations

import argparse
import sys

from src.combat import evaluate_loadout_cycle
from src.config import ARTIFACTS_DIR, LOCK_FILE, SUPPORTED_SERVERS
from src.loadout import LoadoutSimilarityEngine, VALID_LOADOUT_MODES
from src.similarity import OperatorLookupError, SimilarityEngine, VALID_VECTOR_MODES
from src.surface import SurfaceEngine
from src.sync import load_lock, sync_gamedata
from src.vectorizer import build_artifacts, load_artifacts

PROFESSION_LABELS: dict[str, str] = {
    "PIONEER": "뱅가드",
    "WARRIOR": "가드",
    "TANK": "디펜더",
    "SNIPER": "스나이퍼",
    "CASTER": "캐스터",
    "MEDIC": "메딕",
    "SUPPORT": "서포터",
    "SPECIAL": "스페셜리스트",
}

GROUP_LABELS: dict[str, str] = {
    "offense": "화력",
    "survivability": "생존",
    "utility": "운영",
    "kit": "스킬/킷",
    "role": "직군",
}

SKILL_TYPE_KR: dict[str, str] = {
    "MANUAL": "수동 발동",
    "AUTO": "자동 발동",
    "PASSIVE": "패시브",
}

SP_TYPE_KR: dict[str, str] = {
    "INCREASE_WITH_TIME": "자연 회복",
    "INCREASE_WHEN_ATTACK": "공격 회복",
    "INCREASE_WHEN_TAKEN_DAMAGE": "피격 회복",
    "PASSIVE": "패시브",
}

CAPABILITY_KR: dict[str, str] = {
    "cap_arts_damage": "마법딜",
    "cap_true_damage": "트루딜",
    "cap_elemental": "원소피해",
    "cap_healing": "힐링",
    "cap_aoe": "광역/다수타겟",
    "cap_crowd_control": "제어(CC)",
    "cap_slow": "감속/정지",
    "cap_debuff": "디버프",
    "cap_buff_support": "아군지원",
    "cap_dp_gen": "코스트회복",
    "cap_fast_redeploy": "쾌속부활",
    "cap_shift": "강제이동",
    "cap_summon": "소환",
    "cap_stealth_reveal": "은신/위장",
    "cap_survivability_kit": "생존유틸",
}


def _cmd_sync(args: argparse.Namespace) -> int:
    result = sync_gamedata(
        update_lock=args.update_lock,
        force=args.force,
        server=args.server,
        check_only=args.check_only,
    )
    if args.check_only:
        if result.updated:
            print(
                f"[UPDATE AVAILABLE] {result.previous_sha[:10]} -> {result.current_sha[:10]}"
            )
        else:
            print(f"[UP TO DATE] {result.current_sha[:10]}")
        return 0

    status = "UPDATED" if result.updated else "PINNED"
    print(
        f"[{status}] commit={result.current_sha[:10]} "
        f"downloaded={len(result.downloaded_files)} skipped={len(result.skipped_files)}"
    )
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    if args.sync:
        sync_gamedata(update_lock=args.update_lock)
    _, metadata = build_artifacts(artifacts_dir=ARTIFACTS_DIR)
    group_dims = ", ".join(
        f"{g}={len(feats)}" for g, feats in metadata.stat_groups.items()
    )
    print(
        f"[BUILT] server={metadata.server} commit={metadata.commit_sha[:10]} "
        f"operators={metadata.operator_count} dims={metadata.total_dimensions} "
        f"({group_dims}, role={len(metadata.categorical_features)})"
    )
    return 0


def _cmd_similar(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_op, matches = engine.find_similar(
            args.operator,
            top_k=args.top_k,
            mode=args.mode,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    prof_kr = PROFESSION_LABELS.get(src_op.profession, src_op.profession)
    sub_label = src_op.sub_profession_name or src_op.sub_profession_id
    print(
        f"기준 오퍼레이터: {src_op.name} ({src_op.appellation}) [{src_op.char_id}]\n"
        f"  {src_op.rarity}★ | {prof_kr} ({sub_label}) | {src_op.position} | "
        f"HP {src_op.effective_hp} / ATK {src_op.effective_atk} / DEF {src_op.effective_def} / "
        f"RES {src_op.effective_magic_resistance:g} / Cost {src_op.cost} / "
        f"Block {src_op.block_cnt} / BAT {src_op.base_attack_time}s / Range {src_op.range_tiles}\n"
        f"  모드: {args.mode} (Top {len(matches)})\n"
    )
    print(
        f"{'순위':>4}  {'기준점수':>7}  {'화력':>6}  {'생존':>6}  {'운영':>6}  {'킷':>6}  "
        f"{'이름':<16}  {'레어':>4}  {'직군':<10}  {'세부직군':<14}"
    )
    print("-" * 100)
    for rank, match in enumerate(matches, start=1):
        op = match.operator
        p_kr = PROFESSION_LABELS.get(op.profession, op.profession)
        sp_kr = op.sub_profession_name or op.sub_profession_id
        gs = match.group_similarities
        print(
            f"{rank:>4}  {match.cosine_similarity:>7.4f}  "
            f"{gs.get('offense', 0.0):>6.3f}  {gs.get('survivability', 0.0):>6.3f}  "
            f"{gs.get('utility', 0.0):>6.3f}  {gs.get('kit', 0.0):>6.3f}  "
            f"{op.name:<16}  {op.rarity:>3}★  {p_kr:<10}  {sp_kr:<14}"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        comp = engine.compare(args.operator_a, args.operator_b)
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    a, b = comp.source, comp.target
    print(f"비교: {a.name} ({a.char_id}) vs {b.name} ({b.char_id})")
    print(f"  전체 유사도 (스탯+직군): {comp.cosine_similarity_full:.4f}")
    print(f"  순수 스탯 유사도:        {comp.cosine_similarity_stats:.4f}")
    group_line = "  축별 유사도:             " + " | ".join(
        f"{GROUP_LABELS.get(g, g)} {score:.4f}"
        for g, score in comp.group_similarities.items()
    )
    print(group_line + "\n")

    print(f"{'지표':<28}  {a.name:>12}  {b.name:>12}  {'차이(B-A)':>12}")
    print("-" * 70)
    for g_name, diffs in comp.stat_diffs_by_group.items():
        if g_name == "kit":
            continue
        g_kr = GROUP_LABELS.get(g_name, g_name)
        print(f"[{g_kr} / {g_name}] (유사도 {comp.group_similarities.get(g_name, 0.0):.4f})")
        for feat, (va, vb, diff) in diffs.items():
            print(f"  {feat:<26}  {va:>12.2f}  {vb:>12.2f}  {diff:>+12.2f}")
    return 0


def _cmd_detail(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        _, op = engine.resolve_operator(args.operator)
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    prof_kr = PROFESSION_LABELS.get(op.profession, op.profession)
    sub_kr = op.sub_profession_name or op.sub_profession_id
    caps = [
        label for field, label in CAPABILITY_KR.items() if getattr(op.kit, field, 0.0) >= 0.5
    ]

    print(f"=== {op.name} ({op.appellation}) [{op.char_id}] ===")
    print(f"  분류: {op.rarity}★ | {prof_kr} ({sub_kr}) | {op.position} | 기본속성: {op.basic_damage_type}")
    print(
        f"  만렙(신뢰100%): HP {op.effective_hp} / ATK {op.effective_atk} / "
        f"DEF {op.effective_def} / RES {op.effective_magic_resistance:g} / "
        f"Cost {op.cost} / Block {op.block_cnt} / BAT {op.base_attack_time}s / "
        f"Range {op.range_tiles}칸 (폭±{op.range_lateral_width}, 후방 {op.range_back_reach})"
    )
    print(
        f"  화력 지표: 평타DPS {op.dps_raw:.1f} | "
        f"최대 스킬 단일DPS {op.kit.peak_skill_dps:.1f} / 다수DPS {op.kit.peak_skill_total_dps:.1f}"
    )
    if op.trait_description:
        print(f"  특성: {op.trait_description}")
    if op.tags:
        print(f"  태그: {', '.join(op.tags)}")
    if caps:
        print(f"  전술 특성: {', '.join(caps)}")

    if op.talents:
        print("\n[재능]")
        for i, t in enumerate(op.talents, start=1):
            print(f"  {i}. {t.name}: {t.description}")

    if op.skills:
        print("\n[스킬 (최대 마스터리 기준)]")
        for s in op.skills:
            st_kr = SKILL_TYPE_KR.get(s.skill_type, s.skill_type)
            sp_kr = SP_TYPE_KR.get(s.sp_type, s.sp_type)
            if s.is_infinite:
                dur_str = "무한 지속"
            elif s.is_ammo:
                dur_str = "탄약제"
            elif s.duration > 0:
                dur_str = f"지속 {s.duration:g}초"
            else:
                dur_str = "즉발/패시브"
            charge_str = f" | {s.max_charge}스택" if s.max_charge > 1 else ""
            rng_str = f" | 사거리 {s.range_tiles}칸" if s.range_tiles > 0 else ""
            print(
                f"  S{s.slot} {s.name} (Lv.{s.max_level}) "
                f"[{sp_kr} · {st_kr} | SP {s.init_sp}/{s.sp_cost} | {dur_str}{charge_str}{rng_str}]"
            )
            print(f"     {s.description}")

    if op.tokens:
        print(f"\n[소환수 · 함정 · 지원 장치 ({len(op.tokens)}개)]")
        for tok in op.tokens:
            dps_s = f" | DPS {tok.dps_raw:.0f} ({tok.damage_type})" if tok.can_attack else ""
            print(
                f"  - {tok.name} [{tok.kind}] HP {tok.max_hp} / ATK {tok.atk} / DEF {tok.defense} / "
                f"RES {tok.magic_resistance:g} / 저지 {tok.block_cnt} / 코스트 {tok.cost}{dps_s}"
            )
            if tok.description:
                print(f"     {tok.description}")

    if op.modules.count > 0:
        print(f"\n[모듈 ({op.modules.count}개)]")
        for name, tname in zip(op.modules.names, op.modules.type_names):
            print(f"  - [{tname}] {name}")
        print(
            f"  최대 보너스: HP +{op.modules.best_hp_bonus:g} / ATK +{op.modules.best_atk_bonus:g} / "
            f"DEF +{op.modules.best_def_bonus:g} / RES +{op.modules.best_res_bonus:g} / "
            f"ASPD +{op.modules.best_aspd_bonus:g}"
        )

    if op.potentials:
        pot_text = " | ".join(f"잠재{p.rank}: {p.description}" for p in op.potentials)
        print(f"\n[잠재능력]\n  {pot_text}")
    return 0


def _cmd_info(_args: argparse.Namespace) -> int:
    lock_data = load_lock(LOCK_FILE)
    print("=== Lock 정보 (gamedata.lock.json) ===")
    print(f"  Repo:        {lock_data['repo']} ({lock_data.get('branch', 'master')})")
    print(f"  Server:      {lock_data.get('server')}")
    print(f"  Commit SHA:  {lock_data.get('commit_sha')}")
    print(f"  Committed:   {lock_data.get('committed_at')}")
    print(f"  Files:       {len(lock_data.get('files', []))}")

    try:
        _, metadata = load_artifacts(ARTIFACTS_DIR)
    except FileNotFoundError:
        print("\n=== Artifacts ===\n  아직 생성되지 않았습니다. `python -m src.main build`를 실행하세요.")
        return 0

    print("\n=== Artifacts 정보 (artifacts/metadata.json) ===")
    print(f"  Schema:      {metadata.schema_version}")
    print(f"  Commit SHA:  {metadata.commit_sha}")
    print(f"  Operators:   {metadata.operator_count}")
    print(f"  Vector Dim:  {metadata.total_dimensions}")
    print("  Stat Groups:")
    for g_name, feats in metadata.stat_groups.items():
        w = metadata.group_weights.get(g_name, 1.0)
        print(f"    - {g_name} (weight={w}): {', '.join(feats)}")
    print(
        f"    - role (weight={metadata.group_weights.get('role', 1.0)}): "
        f"{len(metadata.categorical_features)} one-hot dims"
    )
    print(f"  Log Scaled:  {', '.join(metadata.log_features)}")
    in_sync = metadata.commit_sha == lock_data.get("commit_sha")
    print(f"  Lock 일치:   {'YES' if in_sync else 'NO (재빌드 필요)'}")
    return 0


def _cmd_surface(args: argparse.Namespace) -> int:
    engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_op, matches = engine.find_closest_surfaces(
            args.operator,
            top_k=args.top_k,
            source_phase=args.source_phase,
            target_phase=args.target_phase,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except (OperatorLookupError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    prof_kr = PROFESSION_LABELS.get(src_op.profession, src_op.profession)
    print(
        f"[일반 모드: 면 vs 면] 기준: {src_op.name} ({src_op.rarity}★ {prof_kr}, {src_op.char_id})\n"
    )
    print(
        f"{'순위':>4}  {'근접도':>7}  {'거리':>6}  {'기준 매칭 지점':<20}  "
        f"{'대상 오퍼레이터':<16}  {'대상 매칭 지점':<20}  {'직군':<8}"
    )
    print("-" * 98)
    for rank, m in enumerate(matches, start=1):
        p_kr = PROFESSION_LABELS.get(m.target.operator.profession, m.target.operator.profession)
        print(
            f"{rank:>4}  {m.closeness:>7.4f}  {m.distance:>6.3f}  {m.source.label:<20}  "
            f"{m.target.operator.name:<16}  {m.target.label:<20}  {p_kr:<8}"
        )
    return 0


def _cmd_match(args: argparse.Namespace) -> int:
    engine = SurfaceEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_pt, matches = engine.match_point_to_surfaces(
            args.operator,
            phase=args.phase,
            level=args.level,
            trust=args.trust,
            top_k=args.top_k,
            target_phase=args.target_phase,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except (OperatorLookupError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    s = src_pt.stats
    print(
        f"[고급 모드: 점 vs 면] 기준 상태: {src_pt.operator.name} ({src_pt.label})\n"
        f"  HP {s['hp']:.0f} / ATK {s['atk']:.0f} / DEF {s['defense']:.0f} / "
        f"RES {s['magic_resistance']:g} / DPS {s['dps_raw']:.1f} / Cost {s['cost']:.0f} / "
        f"Block {s['block_cnt']:.0f} / Range {s['range_tiles']:.0f}\n"
    )
    if matches:
        best = matches[0]
        print(
            f"=> '{src_pt.operator.name} ({src_pt.label})' 상태는 "
            f"'{best.target.operator.name} ({best.target.label})'와 가장 비슷합니다 "
            f"(근접도 {best.closeness:.4f}, 거리 {best.distance:.3f}).\n"
        )
    print(
        f"{'순위':>4}  {'근접도':>7}  {'거리':>6}  {'대상 오퍼레이터':<16}  "
        f"{'매칭 상태':<20}  {'레어':>4}  {'HP':>5}  {'ATK':>5}  {'DEF':>4}"
    )
    print("-" * 88)
    for rank, m in enumerate(matches, start=1):
        ts = m.target.stats
        print(
            f"{rank:>4}  {m.closeness:>7.4f}  {m.distance:>6.3f}  {m.target.operator.name:<16}  "
            f"{m.target.label:<20}  {m.target.operator.rarity:>3}★  "
            f"{ts['hp']:>5.0f}  {ts['atk']:>5.0f}  {ts['defense']:>4.0f}"
        )
    return 0


def _cmd_combat(args: argparse.Namespace) -> int:
    engine = SimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        _, a = engine.resolve_operator(args.operator_a)
        _, b = engine.resolve_operator(args.operator_b)
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    frag = args.fragile / 100.0
    elem_frag = args.elemental_fragile / 100.0
    ca = evaluate_loadout_cycle(
        a,
        skill_slot=args.skill_a,
        enemy_def=args.enemy_def,
        enemy_res=args.enemy_res,
        fragile_pct=frag,
        elemental_fragile_pct=elem_frag,
    )
    cb = evaluate_loadout_cycle(
        b,
        skill_slot=args.skill_b,
        enemy_def=args.enemy_def,
        enemy_res=args.enemy_res,
        fragile_pct=frag,
        elemental_fragile_pct=elem_frag,
    )
    ea, eb = ca.active, cb.active
    ia, ib = ca.inactive, cb.inactive
    print(
        f"[실전 전투 비교] 적 DEF={args.enemy_def:g}, RES={args.enemy_res:g}, "
        f"취약={args.fragile:g}%, 원소취약={args.elemental_fragile:g}%\n"
        f"  A: {a.name} [{ea.skill_name}] ({ca.archetype})\n"
        f"  B: {b.name} [{eb.skill_name}] ({cb.archetype})\n"
    )
    print(f"{'지표':<26}  {a.name:>18}  {b.name:>18}")
    print("-" * 66)
    print(f"{'활성 속성':<26}  {ea.damage_type:>18}  {eb.damage_type:>18}")
    print(
        f"{'평시(비활성) 단일 DPS':<26}  "
        f"{('공격불가' if not ia.can_attack else f'{ia.inactive_single_dps:.1f}'):>18}  "
        f"{('공격불가' if not ib.can_attack else f'{ib.inactive_single_dps:.1f}'):>18}"
    )
    print(f"{'활성 타당 ATK':<26}  {ea.active_atk_per_hit:>18.0f}  {eb.active_atk_per_hit:>18.0f}")
    print(
        f"{'1타 피해 (DPH)':<26}  "
        f"{(f'{ea.hit_damage:.1f}' + (' [5%]' if ea.hit_scratch_floor else '')):>18}  "
        f"{(f'{eb.hit_damage:.1f}' + (' [5%]' if eb.hit_scratch_floor else '')):>18}"
    )
    print(
        f"{'연사 × 타겟':<26}  "
        f"{f'{ea.hit_count}연 × {ea.max_targets}타겟':>18}  "
        f"{f'{eb.hit_count}연 × {eb.max_targets}타겟':>18}"
    )
    print(f"{'활성 단일 DPS (30FPS)':<26}  {ea.single_target_dps:>18.1f}  {eb.single_target_dps:>18.1f}")
    print(f"{'활성 다수 타겟 DPS':<26}  {ea.multi_target_dps:>18.1f}  {eb.multi_target_dps:>18.1f}")
    print(f"{'사이클 평균 단일 DPS':<26}  {ca.cycle_single_dps:>18.1f}  {cb.cycle_single_dps:>18.1f}")
    print(f"{'사이클 평균 다수 DPS':<26}  {ca.cycle_multi_dps:>18.1f}  {cb.cycle_multi_dps:>18.1f}")
    print(
        f"{'첫발동 / 주기 (가동률)':<26}  "
        f"{f'{ca.first_cast_sec:.1f}s / {ca.cycle_sec:.1f}s ({ca.uptime*100:.0f}%)':>18}  "
        f"{f'{cb.first_cast_sec:.1f}s / {cb.cycle_sec:.1f}s ({cb.uptime*100:.0f}%)':>18}"
    )
    print(
        f"{'스킬 화력 의존도':<26}  "
        f"{f'{ca.skill_dps_dependency*100:.0f}%':>18}  "
        f"{f'{cb.skill_dps_dependency*100:.0f}%':>18}"
    )
    print(
        f"{'평시→활성 저지':<26}  "
        f"{f'{ia.inactive_block} -> {ea.active_block}':>18}  "
        f"{f'{ib.inactive_block} -> {eb.active_block}':>18}"
    )
    print(f"{'활성 HP / DEF / RES':<26}  {f'{ea.active_hp:.0f}/{ea.active_def:.0f}/{ea.active_res:.0f}':>18}  {f'{eb.active_hp:.0f}/{eb.active_def:.0f}/{eb.active_res:.0f}':>18}")
    if ca.token is not None or cb.token is not None:
        ta = f"{ca.token.name}({ca.token.cycle_dps:.0f})" if ca.token else "-"
        tb = f"{cb.token.name}({cb.token.cycle_dps:.0f})" if cb.token else "-"
        print(f"{'소환물/장치 (사이클DPS)':<26}  {ta:>18}  {tb:>18}")
        print(f"{'본체+소환물 합산 DPS':<26}  {ca.combined_cycle_dps:>18.1f}  {cb.combined_cycle_dps:>18.1f}")
    return 0


def _cmd_loadout(args: argparse.Namespace) -> int:
    engine = LoadoutSimilarityEngine.from_artifacts(ARTIFACTS_DIR)
    try:
        src_lo, matches = engine.find_similar(
            args.operator,
            skill_slot=args.skill,
            top_k=args.top_k,
            mode=args.mode,
            exclude_same_operator=not args.include_same_operator,
            profession=args.profession,
            rarity=args.rarity,
            same_profession=args.same_profession,
            exclude_same_profession=args.diff_profession,
        )
    except OperatorLookupError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1

    op = src_lo.operator
    cyc = src_lo.cycle
    inact = cyc.inactive
    ev = cyc.active
    prof_kr = PROFESSION_LABELS.get(op.profession, op.profession)
    caps = ", ".join(src_lo.capabilities) if src_lo.capabilities else "-"
    off_txt = "공격불가" if not inact.can_attack else f"{inact.inactive_single_dps:.0f}"
    tok_str = ""
    if cyc.token is not None:
        tk = cyc.token
        tok_str = (
            f"  유틸리티: {tk.name} [{tk.kind}] HP {tk.active_hp:.0f} / DEF {tk.active_def:.0f} / "
            f"저지 {tk.block_cnt} / 코스트 {tk.cost}"
            + (f" / DPS {tk.cycle_dps:.0f} (활성 {tk.active_dps:.0f})" if tk.can_attack else "")
            + f" | 합산DPS {cyc.combined_cycle_dps:.0f}\n"
        )
    print(
        f"[로드아웃 유사도] 기준: {src_lo.display_name} [{src_lo.loadout_id}] ({cyc.archetype})\n"
        f"  {op.rarity}★ {prof_kr} | 활성속성 {ev.damage_type} | "
        f"평시DPS {off_txt} -> 활성DPS {ev.single_target_dps:.0f} (다수 {ev.multi_target_dps:.0f}) | "
        f"사이클DPS {cyc.cycle_single_dps:.0f} (의존도 {cyc.skill_dps_dependency*100:.0f}%)\n"
        f"  첫발동 {cyc.first_cast_sec:.1f}s / 주기 {cyc.cycle_sec:.1f}s (지속 {cyc.active_duration_sec:.1f}s · 가동률 {cyc.uptime*100:.0f}%) | "
        f"저지 {inact.inactive_block}->{ev.active_block} / 사거리 {ev.active_range_tiles}칸\n"
        f"{tok_str}"
        f"  단독 전술 태그: {caps}\n"
        f"  모드: {args.mode} (Top {len(matches)})\n"
    )
    print(
        f"{'순위':>4}  {'유사도':>7}  {'화력':>6}  {'생존':>6}  {'운영':>6}  {'스킬':>6}  "
        f"{'오퍼레이터':<14}  {'장착 스킬':<18}  {'레어':>4}  {'직군':<8}"
    )
    print("-" * 106)
    for rank, match in enumerate(matches, start=1):
        lo = match.loadout
        cop = lo.operator
        p_kr = PROFESSION_LABELS.get(cop.profession, cop.profession)
        gs = match.group_similarities
        print(
            f"{rank:>4}  {match.cosine_similarity:>7.4f}  "
            f"{gs.get('offense', 0.0):>6.3f}  {gs.get('survivability', 0.0):>6.3f}  "
            f"{gs.get('utility', 0.0):>6.3f}  {gs.get('skill', 0.0):>6.3f}  "
            f"{cop.name:<14}  {lo.skill_short_label:<18}  {cop.rarity:>3}★  {p_kr:<8}"
        )
    return 0


def _cmd_gui(_args: argparse.Namespace) -> int:
    try:
        from src.gui import launch_gui
    except ImportError as exc:
        print(
            f"오류: PyQt5 GUI를 불러올 수 없습니다 ({exc}). `pip install PyQt5`로 설치하세요.",
            file=sys.stderr,
        )
        return 1
    return launch_gui([])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stonefish",
        description="Stonefish - 명일방주 오퍼레이터 스탯 벡터화 및 유사도 분석 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sync = sub.add_parser("sync", help="업스트림 ArknightsGamedata JSON 파일 동기화")
    p_sync.add_argument("--update-lock", action="store_true", help="최신 커밋으로 Lock 갱신")
    p_sync.add_argument("--check-only", action="store_true", help="업데이트 여부만 확인")
    p_sync.add_argument("--force", action="store_true", help="캐시 무시하고 다시 다운로드")
    p_sync.add_argument("--server", choices=SUPPORTED_SERVERS, default=None, help="대상 서버 변경")
    p_sync.set_defaults(func=_cmd_sync)

    p_build = sub.add_parser("build", help="캐시된 게임 데이터를 파싱하고 벡터 아티팩트 생성")
    p_build.add_argument("--sync", action="store_true", help="빌드 전에 sync 실행")
    p_build.add_argument("--update-lock", action="store_true", help="--sync와 함께 최신 커밋으로 갱신")
    p_build.set_defaults(func=_cmd_build)

    p_sim = sub.add_parser("similar", help="지정한 오퍼레이터와 스탯이 유사한 오퍼레이터 검색")
    p_sim.add_argument("operator", help="오퍼레이터 이름, 영문명(appellation), 또는 char_id")
    p_sim.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 출력 (기본 10)")
    p_sim.add_argument(
        "--mode",
        choices=VALID_VECTOR_MODES,
        default="full",
        help="full(스탯+킷+직군), stats(순수스탯), offense(화력), survivability(생존), utility(운영), kit(스킬/킷)",
    )
    p_sim.add_argument("--profession", default=None, help="특정 직군만 필터 (예: WARRIOR, CASTER)")
    p_sim.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터 (1~6)")
    p_sim.add_argument("--same-profession", action="store_true", help="같은 직군 내에서만 검색")
    p_sim.add_argument("--diff-profession", action="store_true", help="다른 직군에서만 검색")
    p_sim.set_defaults(func=_cmd_similar)

    p_cmp = sub.add_parser("compare", help="두 오퍼레이터의 유사도와 그룹별 세부 스탯 비교")
    p_cmp.add_argument("operator_a", help="첫 번째 오퍼레이터")
    p_cmp.add_argument("operator_b", help="두 번째 오퍼레이터")
    p_cmp.set_defaults(func=_cmd_compare)

    p_det = sub.add_parser("detail", help="오퍼레이터의 스킬·재능·잠재·모듈 세부 성능 정보 출력")
    p_det.add_argument("operator", help="오퍼레이터 이름, 영문명, 또는 char_id")
    p_det.set_defaults(func=_cmd_detail)

    p_cbt = sub.add_parser("combat", help="적 방어력·마법저항·취약·스킬 발동 조건에서 두 오퍼레이터 비교")
    p_cbt.add_argument("operator_a", help="첫 번째 오퍼레이터")
    p_cbt.add_argument("operator_b", help="두 번째 오퍼레이터")
    p_cbt.add_argument("--skill-a", type=int, choices=(0, 1, 2, 3), default=0, help="A 스킬 슬롯 (0=평타, 1~3=S1~S3)")
    p_cbt.add_argument("--skill-b", type=int, choices=(0, 1, 2, 3), default=0, help="B 스킬 슬롯 (0=평타, 1~3=S1~S3)")
    p_cbt.add_argument("--enemy-def", type=float, default=500.0, help="적 방어력 (기본 500)")
    p_cbt.add_argument("--enemy-res", type=float, default=30.0, help="적 마법 저항 (기본 30)")
    p_cbt.add_argument("--fragile", type=float, default=0.0, help="일반 취약 % (기본 0)")
    p_cbt.add_argument("--elemental-fragile", type=float, default=0.0, help="원소 취약 % (기본 0)")
    p_cbt.set_defaults(func=_cmd_combat)

    p_lo = sub.add_parser("loadout", help="(오퍼레이터 × 장착 스킬) 로드아웃 단위 유사도 검색")
    p_lo.add_argument("operator", help="오퍼레이터 이름 또는 '실버애쉬 S3' / 'char_172_svrash#S3'")
    p_lo.add_argument("--skill", type=int, choices=(0, 1, 2, 3), default=None, help="장착 스킬 슬롯 (미지정 시 최고 스킬)")
    p_lo.add_argument("-k", "--top-k", type=int, default=10, help="상위 K개 로드아웃 출력 (기본 10)")
    p_lo.add_argument(
        "--mode",
        choices=VALID_LOADOUT_MODES,
        default="full",
        help="full(5축전체), stats(순수스탯), offense(화력), survivability(생존), utility(운영), skill(스킬단독)",
    )
    p_lo.add_argument("--include-same-operator", action="store_true", help="같은 오퍼레이터의 다른 스킬도 결과에 포함")
    p_lo.add_argument("--profession", default=None, help="특정 직군만 필터")
    p_lo.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터")
    p_lo.add_argument("--same-profession", action="store_true", help="같은 직군만")
    p_lo.add_argument("--diff-profession", action="store_true", help="다른 직군만")
    p_lo.set_defaults(func=_cmd_loadout)

    p_surf = sub.add_parser("surface", help="[일반 모드] 두 오퍼레이터의 육성 면(레벨×신뢰도) 최소 거리 탐색")
    p_surf.add_argument("operator", help="기준 오퍼레이터 이름, 영문명, 또는 char_id")
    p_surf.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 출력 (기본 10)")
    p_surf.add_argument("--source-phase", type=int, choices=(0, 1, 2), default=None, help="기준 정예화 제한")
    p_surf.add_argument("--target-phase", type=int, choices=(0, 1, 2), default=None, help="대상 정예화 제한")
    p_surf.add_argument("--profession", default=None, help="특정 직군만 필터")
    p_surf.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터")
    p_surf.add_argument("--same-profession", action="store_true", help="같은 직군만")
    p_surf.add_argument("--diff-profession", action="store_true", help="다른 직군만")
    p_surf.set_defaults(func=_cmd_surface)

    p_match = sub.add_parser("match", help="[고급 모드] 특정 정예화·레벨·신뢰도 점과 가장 비슷한 육성 상태 탐색")
    p_match.add_argument("operator", help="기준 오퍼레이터 이름, 영문명, 또는 char_id")
    p_match.add_argument("--phase", type=int, choices=(0, 1, 2), required=True, help="기준 정예화 단계 (0/1/2)")
    p_match.add_argument("--level", type=int, required=True, help="기준 레벨 (1~최대레벨)")
    p_match.add_argument("--trust", type=int, default=100, help="기준 신뢰도 0~100 (기본 100)")
    p_match.add_argument("-k", "--top-k", type=int, default=10, help="상위 K명 출력 (기본 10)")
    p_match.add_argument("--target-phase", type=int, choices=(0, 1, 2), default=None, help="대상 정예화 제한")
    p_match.add_argument("--profession", default=None, help="특정 직군만 필터")
    p_match.add_argument("--rarity", type=int, choices=range(1, 7), default=None, help="특정 레어도 필터")
    p_match.add_argument("--same-profession", action="store_true", help="같은 직군만")
    p_match.add_argument("--diff-profession", action="store_true", help="다른 직군만")
    p_match.set_defaults(func=_cmd_match)

    p_info = sub.add_parser("info", help="현재 Lock 파일 및 벡터 아티팩트 상태 확인")
    p_info.set_defaults(func=_cmd_info)

    p_gui = sub.add_parser("gui", help="오퍼레이터 유사도 테스트용 PyQt5 데스크톱 GUI 실행")
    p_gui.set_defaults(func=_cmd_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
