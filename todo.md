- 모델 개선: 최근 대량의 데이터가 확보되었으므로 이제 남은 것은 테스트와 벤치마킹이 될 것 같음
- 맵 뷰어에 내장된 시뮬레이터 개선

---

# 시뮬레이터 기믹 구현 TODO 체크리스트

> 기준 벤치마크:
> - **최신 전체 기준 (`g13`, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.34%** (10,781/15,775, `g12` 68.30% → **+0.04pp / +7 clears**) · 3★ **56.34%** (8,887, **+0.14pp / +22**) · AvgKill **79.65%** (**+0.05pp**) · Unsupported gimmick fails **2,300 → 1,698 (-602건, -26.2%)** · Timeouts **38** · Clean Non-Camp **n = 10,463** (**+1,796 신규 편입**, **68.67%**, 3★ **57.14%**) · Gimmick Non-Camp **n = 5,312** (**67.70%**, `g12` 67.29% → **+0.41pp**) · Clean Static Core **n = 9,341** (**+1,601 신규 편입**, **72.08%**, 6,733/9,341, Normal **74.65%** / CM **59.96%** **+1.52pp**, 3★ **60.44%**) · `act27side` **208 → 211 (+3)** · `act42side` **193 → 197 (+4)**
> - **이전 전체 기준 (`g12`, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.30%** (10,774/15,775, `g11` 67.95% → **+0.35pp**) · 3★ **56.20%** (8,865) · AvgKill **79.60%** · Timeouts **47 → 38 (-9건)** (`act38side_10` 4→0, `act35side_09` 3→0, `act35side_s04` 2→1, `act32side_ex08` 7→4) · Clean Non-Camp **n = 8,667** (+1,193 신규 편입, **69.12%**, 3★ **57.07%**) · Gimmick Non-Camp **n = 7,108** (**67.29%**, `g11` 65.6% → **+1.69pp**) · Clean Static Core **n = 7,740** (+1,054 신규 편입, **72.47%**, 5,609/7,740, Normal **75.19%** / CM **58.44%**, 3★ **60.26%**)
> - **이전 전체 기준 (`g11`, `records/zoot_full_actions.jsonl`, `n = 16,014`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **67.95%** (10,881/16,014, `g10` 66.83% → **+1.12pp / +179 clears**, `F→T +192 / T→F -13`, 14.8:1) · 3★ **56.16%** (8,993, **+1.29pp / +207**) · AvgKill **79.41%** (**+1.05pp**) · Timeouts **48 → 47** (`act43side` 10 → 3) · Clean Non-Camp **n = 7,474** (**70.7%**) · Gimmick Non-Camp **n = 8,540** (**65.6%**) · Clean Static Core **n = 6,686** (**73.87%**, 4,939/6,686, Normal **77.0%** / CM **59.8%**, +205 신규 편입; 동일 `g10`-clean `n = 6,481` 기준 **73.38% → 73.66%, +0.28pp / +18**)
> - **이전 전체 기준 (`g10`, `records/zoot_full_actions.jsonl`, `n = 16,014`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **66.83%** (10,702/16,014, `g9` 65.42% → **+1.41pp / +226 clears**, `F→T +252 / T→F -26`, 9.7:1) · 3★ **54.86%** (8,786, **+1.17pp / +188**) · AvgKill **78.4%** · Timeouts **65 → 48 (-17, `act14side` 17건 전량 해소)** · Clean Non-Camp **n = 7,262** (**70.2%**) · Gimmick Non-Camp **n = 8,752** (**64.1%**) · Clean Static Core **n = 6,481** (**73.38%**, 4,756/6,481, Normal **76.5%** / CM **59.5%**; 동일 `g9`-clean `n = 6,375` 기준 **71.89% → 73.55%, +1.66pp**)
> - **이전 전체 기준 (`g9`, `records/zoot_full_actions.jsonl`, `n = 16,014`, 1,855개 스테이지, 1,753개 로컬 캐시, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **65.42%** (10,476/16,014) · 3★ **53.69%** (8,598) · AvgKill **77.36%** · Clean Non-Camp **n = 7,154** (**68.76%**) · Clean Static Core **n = 6,375** (**71.89%**, 4,583/6,375, Normal **75.13%** / CM **57.95%**) — `g8` 대비 Clean Static Core **+1,176건 편입**(신규 해제: `act17side`/`act12side`/`act13side`/`act18side`/`act16d5`/`main_15`), `g8` 동일 로컬 캐시(`zoot_plus.jsonl`, `n = 5,259`) 비교 **60.77% → 61.08% (+0.30% / +16 clears, `F→T +34 / T→F -18`)** · Orig Clean Core(`n = 2,442`) **65.72% → 66.13% (+10 clears)**
> - **이전 전체 기준 (`g8`, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **65.69%** (10,362/15,775, `g7` 62.47% → **+3.22% / +508 clears**, `F→T +522 / T→F -14`) · 3★ **54.00%** (8,518, **+3.72% / +587**) · Clean Static Core(`n = 5,199`) **72.98%** (3,794/5,199, `g7` 69.69% → **+3.29% / +171**, Normal **76.2%** / CM **59.4%**) · Orig Clean Core(`n = 2,464` vs `g6`) **73.86%** (`g6` 72.81% / `g7` 70.58% → **+3.29% / +81**, `F→T +82 / T→F -1`)
> - **이전 (`g7`)**: Overall Clear **62.47%** (9,854/15,775, `g5` 61.92% → **+0.55% / +106 clears**) · 3★ **50.28%** (7,931) · Orig Clean Core(`n = 1,093` exact match) **70.45%** (`+0.00%`, 회귀 0) · `p0_g6_v2` 공통(`n = 3,420`) **58.92% → 60.09%** (**+1.17% / +40 clears**)
> - **이전 (`g6`)**: P0 타깃 그룹(`n = 3,321`) **51.2%** (1,700/3,321, `g5` 47.9% → **+3.3% / +110 clears**) · Orig Clean Core(`n = 1,130`) **70.97%** (`+0.09%`, 회귀 0) · New Clean Pool(`n = 1,836`) **65.90%**
> - **이전 (`g5`)**: Overall Clear **61.92%** (9,748) · 3★ **50.17%** (7,898) · Clean Static Core **72.2%** (Normal **75.0%** / CM **60.3%**)
> - **RL 목표선**: Overall Clear **75~78%** · Clean Static Core **82~85%** + Negative/Precision 테스트 구축

---

## 완료된 기믹 (`g1` ~ `g5`)

- [x] Ch.15 및 비전투 `notCountInTotal + lp=0` 오브젝트(`enemy_10072_mpprhd`, `enemy_10082_mpweak`, `enemy_1420_lrmm`, `enemy_1421_lrchld`, `enemy_1334_ristar`) 및 우호 NPC(`enemy_30xx`, `enemy_1313_wdfmr*`) 타겟팅/저지/종료 제외 (`is_untargetable`)
- [x] 오염·이벤트 타일(`tile_toxic*`, `tile_creep*`, `tile_deepsea`, `tile_ice*`, `tile_pollution*`, `tile_ftplant*`) 상시 고정 DoT 오판 제거 및 `tile_infection` ATK/ASPD 버프 반영
- [x] 221종 비폭발 적 `2.2× ATK` 사망 오폭발 버그 제거 및 장진주 `신싱` 무기 소모형 분열(`death_spawn_consume_on_attack`)
- [x] Ch.09 석주(`trap_043_dupilr`) 미파괴 시 경로 차단 및 붕괴 후 원본 경로 기반 동적 재탐색
- [x] 론 트레일(`act25side`) 초기 중력(`trap_121_gractrl`), 행성 파편(`enemy_1334_ristar`) 트랙 끝 장애물, 중력 센서(`tile_grvtybtn`), 순/역중력 ±50% 이속 보정
- [x] 스툴티페라(`act17side`) 명흔 위 저지 불가(`unblockable_on_creep`), 명흔 위 은신(`stealth_on_creep`), 상태이상 시 회피 무효, 성도의 손(`trap_060_bouncy`) 명흔 제거+직선 대미지/기절
- [x] 도솔레스(`act12side`) 만조(`trap_042_tidectrl`), 심해 침식(`drown_dps`), 비저지 물리 회피, 방수 코팅(`trap_046_oxygen`) 공속 패널티 제거
- [x] 이상도시(`act20side`) 기간제/체력 조건부 물리 회피, 비저지 피감(`"저지당하고 있지 않을 때"`), 자율차 출발점(`trap_080_garage`) + 회전판(`trap_081_turngear`) 기본 주행
- [x] 다크나이츠(`act9d0`) 휴면 살카즈(`dormant_duration_sec`) 및 보초 경보 AI(`is_sentinel`)
- [x] 카르네발레(`act38side`) 광란의 시간(`t >= 20s`) 은신/피감 무효화 및 불꽃 발사기(`trap_186_cnvfwks`) 주변 8칸 `+50% ATK` 오라
- [x] 르네상스/호르투스(`act26side`) 파손 목교(`tile_woodrd`, `dynamic <= 0`) 경로 차단 및 다리 수리(`trap_119_rdrepair`)
- [x] 사막/해적(`act39side`) 유사(`tile_quicksand`) 이속 저하 및 비보스 침몰 즉사, 진흙(`tile_mire`) 감속
- [x] 레인보우 식스(`act32side`) 바리케이드(`trap_141_sheltr`) 경로 차단, EDD(`trap_145_edd`), 마테오 대위 연막탄 영구 은신 오판 제거
- [x] 아델/극장(`act43side`) 카메라 존(`trap_247_crfilm`) 3칸 폭 투사 및 피감 해제/속박·취약
- [x] 라테라노(`act42side`) NPC 포탑(`trap_236_hlnpcs`) 주기 공격
- [x] 조건부 적 플래그 오파싱 수정 (`enemy_10141_xdpeng` 파울비스트, `enemy_10115_ymghol` 토둔 닌자, `enemy_1390_dhsbr` 훼이/추훼이, 방향성 실드 피감 상한)
- [x] 쉐라그(`act46side`) 눈사태 유발 장치(`trap_267..269_xdmac*`) 3칸 폭 물리 대미지/기절
- [x] **(g6)** 비전투 환경 오브젝트(`enemy_10092_hlslp*` 드림 타일, `enemy_10111_ymgpck*` '어떤 운명', `durcar`, `ltrock`, `duchns`, `dufrbl_2`, `msfsui`, `ymillu`) `is_untargetable` / `block_cost=0` 처리
- [x] **(g6)** 쉐라그(`act46side`, `env_037_act46side`, **28.5% → 41.5%, +13.1%**) 성녀상(`trap_265_xdice1`) 경보 게이지·자동 눈사태·`xdplat` 보호·`xdmush` 차폐, `xdbird*` 고지대 착륙/대기, `xdsnow`/`xdturt` 고지대 충돌, `xdelk` 각력 대결 차지 기절
- [x] **(g6)** 제14장(`main_14` **50.0% → 61.1%, +11.1%** · `tough_14` **36.5% → 45.3%, +8.8%**) `영혼의 소용돌이`(`enemy_1428_lrsoul`) 흡수(`lrwzrd`/`lrmzrd`/`lrtsia`/`trap_159_lrcore`) 및 활성 오리지늄 폭풍(`enemy_1420_lrmm`) 오라·오염·비콘(`enemy_1421_lrchld`) 정화
- [x] **(g6)** 화산/온천 증기(`act27side`, `env_007_act27side`, **56.2% → 55.7%, -0.6%**) 경관 분수(`trap_122_stmpq`)·탄산수 병(`trap_123_stmbot`) 하얀 증기 보호(피감/분홍 증기 면역), `ddlamb`/`tplamb`/`rllamb` 분홍 증기 생성 1회 폭발+원소손상, `rllamb` 첫 공격 폭발
- [x] **(g6)** 론 트레일(`act25side`, **52.3% → 52.6%, +0.3%**) 행성 파편(`enemy_1334_ristar`) 중력 전환/인접 아군 추진 슬라이딩 충돌 대미지·기절
- [x] **(g6)** 카르네발레(`act38side`, `env_020_act38side`, **39.7% → 44.8%, +5.0%**) 도화선(`tile_cnvfuse*`) `line_inedex` 기반 광란의 시간 트리거, `trap_186_cnvfwks` 주기 마법+소각 손상, `퍼레이드 간식 카트`(`enemy_10037_cnvpcar*`) 저지 시 자폭
- [x] **(g6)** 아츠/토둔(`act44side`, `env_act44side_level_ctrl`, **46.7% → 61.3%, +14.7%**) 토둔 닌자/종사(`enemy_10115_ymghol*`) 구덩이 위장/은신 해제, `ymgds` 강제이동 기절, `ymgsld` 실드 파괴/방깎, `trap_252_pckstp` 및 은총 시스템
- [x] **(g6)** 라테라노/수면(`act42side`, `env_act42side_level_ctrl`, **60.6% → 63.1%, +2.4%**) `tile_sleep_road`/`tile_sleep_wall`, `trap_235_hlnpcm` 각성(+5 DP/+1 배치상한), `trap_237_hlnpcb` 주기 힐, `defense_buff_add_if_cancelable_buff[enemy]`
- [x] **(g6)** 제16장(`main_16`, **56.8% → 60.4%, +3.6%**) 은폐 갱도(`trap_270_spawnp`) 광부 유격대 소환·교전/저지(`enemy_10120_uaghst*`, `enemy_10123_uareap*`), 오염 시설(`trap_271_fowstn`)
- [x] **(g6)** 공통 룬/버프 일반화 (`env_system_new`, `env_gbuff_new`/`env_gbuff_new_with_verify`, `enemy_talent_blackb_add`/`mul`, `enemy_skill_blackb_mul`, `cbuff_max_cost` 동적 상한, `trap_272_nomstn`, `trap_020_roadblock`, `trap_097_hstone`)
- [x] **(g6)** 제12장(`main_12` **72.7% → 68.2%**, `tough_12` **62.4% → 61.2%**) `enemy_1313_wdfmr` 스폰 차단 해제(`isUnharmfulAndAlwaysCountAsKilled` 예외)·아군 확인 기반 `cbuff_max_cost` 동적 확장·`trap_111_wdfarm` `+5 max_dp`·밀정(`enemy_1314_wdnjd*`) 첫 타격 `2.0× ATK` (단, `12-15` `어긋난 살카즈 첩보관` 4건 후속 확인 필요)
- [x] **(g7)** 스툴티페라(`act17side`, **54.1% → 63.7%, 공통 +10.3% / +21**) `tile_creep` `mode=0/1` 구분·주기적 동적 확산·합성 맵 폴백·`spreads_creep_on_death`·성도의 손(`trap_060_bouncy`) 제거 연동
- [x] **(g7)** 쉐라그 눈사태(`act46side`, **41.5% → 55.0%, 공통 +13.4% / +16**) 트루 대미지 전환·적 밀치기·아군 고지대/플랫폼/후방 빈 칸(`c_ok` vs `c_fail`+기절)·`trap_268_xdmac2` 잠금·`trap_269_xdmac3` 차폐 분리·`bad_duration` 쿨다운
- [x] **(g7)** 라테라노(`act42side`, **63.1% → 65.2%, 공통 +1.6% / +3**) `enemy_10088_hlsnip*` 탄약 제한·제자리 장전(침묵 시 정지)
- [x] **(g7)** 브레이크 디 아이스(`act14side`, **42.2%**) `trap_050_blizzard` 적 냉기/빙결+바람 밀치기·초기 쿨다운 분산·`tile_icetur_*` 확장
- [x] **(g7)** 대황성(`act31side`, **64.1%**) `env_010_act31side_pollute` 청정 논밭 `+50 HP/s` 회복 vs 초기 오염(`init_pollut_value`) 도트·조건부 은신, `trap_139_dhtl` 등록
- [x] **(g7)** 범용 P1 타일/장치 등록 & 구현: `trap_103_ymdgct` 고저차 대미지 보정(`1.3×`/`0.7×`), `tile_yinyang_road`/`wall` 음양 상극(`0.6×`/`1.4×`) 및 동색 저지, `tile_passable_wall`/`tile_stairs`/`tile_merope`/`tile_rarope` 등록
- [x] **(g7)** `trap_111_wdfarm` 다중타깃/광역 스플래시 피격 및 자동스킬 트리거(`max_dp < max_dp_ceil`), 제16장 메딕의 부상 `광부 유격대` 치유 연동 (`MinerUnit.max_hp` 경고 해소; 단, `main_16-09` 1건 회귀)
- [x] **(g8)** 오퍼레이터 스킬 파싱 수정 (Python↔Rust 패리티): 에이야퍄들라 S2(`fk=3.70`·`1.25` 스플래시·`0.5×` 반감·M3 `-25%` 마저깎, **61.8% → 71.5%, +378**), 전장 전체 사거리(`is_global_skill_range`: 골든글로우 S3 **34.5% → 50.3%**, 라플란드 더 데카덴차 S3 **33.3% → 45.5%**, 르무엔 S2 **14.7% → 23.5%**, 에이야퍄들라 알터 S3 **35.5% → 38.2%**, 앰브리엘 S2), 토가와 사키코 S1(`atk_scale_3` 순차 합산 `4.22×`, **36.2% → 42.9%**), 르무엔 S2(`attack@main_atk_scale=1.8`·회피 무시), 리 S3(`skill_taunt_delta=+1`·비목표 범위 내 밀치기, **28.6% → 37.1%**)
- [x] **(g8)** 적 파싱 및 니어 라이트 시야 등(`trap_048_neonlamp`, `trap_328_newlamp`) 구현: `sleepbuff.sleep_duration`(`enemy_1181_napkgt*` 50s 수면+등불/아군 시야 각성, `act13side` **64.9% → 89.2%, +63**), `revive.unmovable_duration`(`enemy_1303_mhshep*`/`mhwolf` 150s 휴면, `act23side_04` **60.0% → 90.0%**), `bleed.hp_ratio`/`bleed.damage`(`enemy_1164_bmbmot*` 자해 출혈, `act12side_s04` **0.0% → 46.2%**), 기간제/물리 회피 상태이상 해제(`dodge_disabled_by_status`: `enemy_1258_durman*`)
- [x] **(g8)** 론 트레일(`act25side`, **52.6% → 63.8%, +34**) 행성 파편(`enemy_1334_ristar`) 직교 아군 추진 시 중력 방향 연쇄 슬라이딩(`act25side_ex01` **0.0% → 20.0%**) 및 `'교차로'`(`enemy_1331_cbsisy*`) 인접 파편 밀치기(`act25side_ex06` **0.0% → 73.3%, +11**)
- [x] **(g9)** 스툴티페라 나비스(`act17side`, **64.2% → 68.1%, +3.9% / +11 clears**) `trap_061_creep` 등록, `mode=0` 전체 활성화 오판 버그 수정, `'신탁 도살자'`(`enemy_1529_dsdevr`) `swallow` 처리
- [x] **(g9)** 니어 라이트(`act13side`, **75.2%**) `night_map_default` 글로벌 버프, `trap_049_candle` 카드/조명 등록, `neon_lamp`+`candle_lamp`+아군 전방 2칸 시야 각성 Python↔Rust 패리티, `enemy_1185_nmekgt_2`(`backstab`), `enemy_1524_bldkgt`(`bloodpool`/`summonbldbld`/`reborn`) 구현
- [x] **(g9)** 링거링 에코스(`act18side`, **49.2%**) `character_in_magiccircuit_env` Flux 광선 추적(아군/회전판 굴절·SP 배율), `trap_062_magicstart`/`trap_063_magicturn`/`trap_064_magiccircle`, `tile_magic_circle*`, `enemy_1243_ltswar_2`(`fourdirattack`) 구현
- [x] **(g9)** 도솔레스(`act12side`, **56.0% → 59.8%, +3.8% / +8 clears, 회귀 0**): `trap_040_canoe`/`trap_041_fcanon` 등록, `waterproof_tiles` 심해·만조 피해 차단, `trap_042_tidectrl` 실제 지속시간 파싱, `char_skill_blackb_add` 처리
- [x] **(g9)** 화중인(`act16d5`, **50.9% → 52.8%, +1.8% / +3 clears**): `tile_yinyang_switch` 동적 음양 반전, `trap_026_inverter` 카드 등록, `enemy_1526_sfsui` 스킬 파싱
- [x] **(g9)** 제15장 PRTS(`main_15`): `tile_mpprts_enemy_born`, `trap_227_mpweak` 등록 및 `enemy_10072_mpprhd` 비전투 제외 정리
- [x] **(g9)** 공통 지형/장치/룬: `tile_wooden_wall`, `trap_010_frosts`(3×3 냉기 펄스), `enemy_skill_radius_mul`(십자/직선 과확대 방지 보정 포함), `map_tile_blackb_mul/add/assign`, `enemy_dynamic_ability_new`(`unbalancedimmue`/`unblockable`/`camouflage`) 확장
- [x] **(g9)** 보스/적 기믹: `'황제의 칼날'`(`enemy_1520_empgrd`) 검은 안개(`black_fog_zones`: -50 ASPD, 50% 피감) & `blackringp1/2`, `머드락`(`enemy_1511_mdrock`) `refreshshield`(보호막 주기 갱신·+50 ASPD) & `occupy`, 제14장 `enemy_1431_lrmzrd`(`summonfireball`)
- [x] **(g9)** 핵심 오퍼레이터 정확도 수정 (Python↔Rust 패리티): 수르트 S3 체력 감소 램프 패리티(`20.0% → 52.4%`), 실버애쉬 S3 자가 방깎 오파싱 수정, 미즈키 S1(1재능 마법 추가타 `talent_scale=3.0`·2재능), 무에나 S3(1재능 `1.13×/1.18×`·2재능 트루 반사), 페넌스 S3(보호막 가시 이중 반사 제거·스킬 공격력 반영), 리 S3(2재능 기절/빙결 상쇄·반격)
- [x] **(g10)** 고저차 계단 경로 탐색 (`tile_passable_wall` ↔ `tile_stairs` Python↔Rust 패리티, `act23side` **53.6% → 71.2%, +39 / -0**, `act23side_01` 7/10 → 9/10)
- [x] **(g10)** 플레이어 배치 트랩/장애물(`trap_001_crate` 등) 좌표 기반 퇴각 및 동적 재탐색 (`native_bridge.py`, `engine.rs`)
- [x] **(g10)** `t=0` `ACTIVATE_PREDEFINED` 즉시 해금 수정 + 도솔레스(`trap_042_tidectrl`) 유한 만조 구간 및 `sea_drown[enemy]`(-40% 이속, -60 ASPD, 40/100 트루 도트) 구현 (`act12side` **58.0% → 80.8%, +51 / +69 -18**, `DH-S-4` 0/14 → 11/14)
- [x] **(g10)** 브레이크 디 아이스(`trap_050_blizzard`) 유한 지속시간(`duration_left`) 만료 처리 및 쿨다운 정상화 (`act14side` **44.0% → 62.9%, +33 / -0**, 타임아웃 **17건 → 0건**, `BI-6` 0/10 → 7/10)
- [x] **(g10)** 오리지늄 얼음 결정(`trap_010_frosts`) 공식 수치 보정 (`init_cd=15s`, `cd=15s`, 냉기 `10s`)
- [x] **(g10)** 오리지뉴턴트 더스트(`act17d0`) 토석 구조물(`trap_032_mound`), 모래 폭풍(`trap_036_storm`), 방호벽 보강(`trap_034_machst`) 등록 및 풍상 차폐 판정 구현 (`act17d0` **33.1% → 86.3%, +74 / -0**, `OD-1` 0/5 → 5/5)
- [x] **(g10)** `night_map_default_new` 지원 + 핵심 오퍼레이터 파싱/기믹 패리티 수정: 리드 알터 S3(사망 마법 폭발 6단 연쇄 + 도트, **40.0% → 46.7%**), 노시스 S3(기본 공격력 분리, +130 ASPD, 빙결 연장 및 종료 시 `6.0×` 파쇄), 총웨 S3(1재능 치명 기대 배율 `1.175×`, 2재능 스킬 처치 +3 SP, **50.0% → 52.2%**)
- [x] **(g10)** 오프라인 패리티 테스트 `test_g10_pathfinding_crates_tide_blizzard_sandstorm_and_ops_parity` 추가 및 통과
- [x] **(g11)** 사전 배치 스토리 오퍼레이터(`predefines.characterInsts`) 자동 투입 + 우르수스 방패병(`trap_024_npcsld`) 배치 (`main_08-09` **+17/-0**, `a001_03` +5, `tough_14-18` +5 등 `main` +19)
- [x] **(g11)** 동적 웨이브 연동 `ACTIVATE_PREDEFINED` 해금 타이밍(`unlock_wave_idx`, `unlock_rel_sec`) (`act12side` **80.8% → 82.6%, +4/-0**)
- [x] **(g11)** 휴면/수면 및 수명 소모 적 탤런트 보강: `mode.enemy_crrol[lifetime].hp_ratio` (`act43side` **48.2% → 54.8%, +11/-0**, 타임아웃 **10 → 3**), `sleep.interval` (`act30side` **73.7% → 91.4%, +33/-0**, `RS-EX-6` +13, `RS-EX-8` +10), `sleepwalking.unmove_duration`, `sleep2wake.sp_warning/sp` (`act45side` **56.4% → 64.5%, +14**)
- [x] **(g11)** 더블린 잔불/잿불 타수 부활(`Revive[Trigger].prop_max_hp`, `ember_hits`/`ember_duration_sec`) 및 영구 은신 오판 제거 (`act22side` **64.4% → 76.6%, +23/-0**)
- [x] **(g11)** 카르네발레 보스 `'카르네발레 주인공'`(`enemy_1560_cnvlap`) 1페이즈 부동(`p1_immobile`) 구현
- [x] **(g11)** `act48side` 분수대 수조(`trap_279_pirene`, `tile_act48side`, `env_040_act48side`) 아군 치유 연동 및 꽃향기 오라(+2 SP/s, 적 이속 -20%, 적 명중률 -40%) 구현 (`act48side` +1)
- [x] **(g11)** `act29side` 조화 장치(`trap_134_condtr`, `trap_135_portlent`, `trap_136_portlexi`, `env_008_act29side_audio_type_switcher`) 열정(+50 ASPD)/침울(+60% ATK, -10 ASPD) 오디오 페이즈 버프 구현 (`act29side` **70.2% → 73.3%, +8**)
- [x] **(g11)** Rust `SimWorld` 미사용 `tide_*` 경고 정리(경고 0개) 및 오프라인 패리티 테스트 `test_g11_predef_units_wave_unlock_sleep_ember_carnival_fountain_audio_parity` 추가·통과
- [x] **(g12)** 조건부 적 피해감소(`damage_reduction`) 오적용 수정 및 보스 타임아웃 해소: `enemy_1558_sgactr`(`gems.damage_resistance`는 `enemy_10009_sggem` 생존 시에만 적용, `AS-9` **8/10 → 10/10**, `AS-S-4` **10/14 → 11/14**), `enemy_1292_duskld_2`(`aura.damage_resistance` 부활 후 적용, `FC-EX-8` **4/12 → 5/12**), `enemy_1568_dirctr`(카메라 존 피감 해제), `enemy_1560_cnvlap`(광란의 시간/`t>=45s` P1 이동 해제, `PV-10` **5/10 → 8/10**, 타임아웃 **4 → 0**), `enemy_1551_bolicp` + 폭발성 통(`trap_142_barrel`, `CR-EX-8` 타임아웃 **7 → 4**)
- [x] **(g12)** 명일방주 원본 SPFA 방식 **4방향 역방향 최단거리 + `(우, 하, 좌, 상)` 타이브레이킹** 경로 탐색(`_find_ground_path` / `find_ground_path_rs`) 및 동적 장애물 회수 시 생환 적 재탐색(`reroute_for_crates` `was_detoured` + `force_recompute`) Python↔Rust 패리티 구현 (`WR-EX-6` 일반 모드 **0/10 → 8/10**, 전체 Clean Static Core **+31 clears**)
- [x] **(g12)** 상위 미구현 이벤트 환경 6종 + 장치/타일 구현(Python↔Rust 패리티): `act35side` (`env_017_act35side`, `trap_181_sgray`, `trap_182_sglink`, `enemy_10009_sggem`), `act33side` (`env_012_act33side`, `trap_148_amblls`, `trap_147_spblls`, **73.8%**), `act45side` (`env_034_act45side_light` 회전 스포트라이트 + `act45side_ally/enemy_global_buff` 상시 적 버프 오판 제거, `trap_249_mjcsdw`), `act49side` (`env_037_act49side_print_manager`, `tile_character*`, `trap_285..295_*`), `act41side` (`env_026_act41side`, `trap_218..221_*`), `act43side` (`env_031_act43side`, `trap_248_crprop`) + `act1break` 과일/상자(`trap_172..176_*`)
- [x] **(g12)** 고빈도 적 스킬 파싱 및 실행 구현: `enemy_8014_mcnelp`(`courage`), `enemy_8012_mcnd`(`shield`), `enemy_10123_uareap_2`(`skyprojectile`), `enemy_10116_ymgtop_2`(`switchmodetrigger` 회전 AoE), `enemy_10144_xdelk_2`(`skill`), `enemy_10039_cnvber_2`(`bigattack`) 및 오프라인 패리티 테스트 `test_g12_crate_removal_conditional_dr_events_and_enemy_skills_parity` 추가·통과
- [x] **(g13)** 배리어 조건부 피감(`dmg_red_only_with_barrier`) Python↔Rust 패리티 구현 및 비전투 석상 제외: `enemy_10091_hlsttu*`(`is_untargetable`, `act42side` **193 → 197, +4**), `enemy_10128_fearpj`(10% HP 배리어 연동), `enemy_1545_shpkg`(돌리 1,200 배리어 연동 + `burst` 1.4/0.5× 보정, `act27side` **208 → 211, +3**)
- [x] **(g13)** 제13장 적 및 고빈도 보스 스킬 구현: `enemy_1367_dseed`(`block_cost=0`/자해), `enemy_1369_bmbcar1`/`enemy_1370_bmbcar2`(중립 폭탄 아군 오폭 방지), `enemy_1266_nhapos`(오염 오라), `enemy_1273_stmgun`(`cannon`), `enemy_1543_cstlrs`(`becomestar` 등), `enemy_1417_mmdudu`(`rockyou`), `enemy_10085_hllevi`(`roar`) — `SPECIAL_UNSUPPORTED_ENEMY_SCRIPTS` 4건 해제
- [x] **(g13)** 상위 누락 장치 20종·타일 7종 등록 및 7종 액티브 핸들러 구현(Python↔Rust 패리티): `trap_125_bonore`, `trap_140_dhsb`(오염 논밭 정화), `trap_087_allady`, `trap_117_ltstat`, `trap_006_antidr`(대공 마법딜+둔화), `trap_078_rmtarms`(근접 적 물리 사격), `trap_184_vtarsn`, `trap_126_outset`, `trap_156_dsshell`, `trap_092_vgctrl`, `trap_316..318_ub*`, `trap_329_rift`, `trap_273..282_pyc*/ctl*` · 타일 `tile_balloon*`/`tile_sandrope*`/`tile_green`/`tile_*_cooperate` (잔여 미구현 타일 3종·4건뿐)
- [x] **(g13)** 상위 룬 반영: `strife_mode_feature`, `global_enemy_taunt_level_pow`, `char_talent_blackb_assign`, `env_038_act47side`/`env_044_act51side`/`env_039_act50side`/`env_v073_mainline17*`, `enemy_talent_blackb_mul/add`의 `periodic_damage.damage`·`bleed.hp_ratio` 매핑 (`main_06-05` CM 자해 중단 등) 및 오프라인 패리티 테스트 `test_g13_barrier_dr_ch13_pump_antidr_and_boss_skills_parity` 추가·통과

---

## `g14` 우선 과제 (다음 고ROI 타깃)

- [ ] **잔여 타임아웃 해소 (38건)** 및 **`WR-EX-6` (`act16d5_ex06`) 하드모드(CM) 상자 회수 타이밍 정밀화**
- [ ] **0%대 Clean Static 핵심 스테이지 정밀 진단**: `HS-S-4` (`act31side_s04`, 0/15), `HS-S-3` (`act31side_s03`, 0/12), `CV-EX-6` (`act28side_ex06`, 3/18), `OS-S-5` (`act46side_s05`, 0/14), `H6-4` (`hard_06-04`, 0/14), `CW-EX-1` (`act25side_ex01`, 5/19), `MT-S-2` (`act42side_s02`, 2/15), `AS-EX-1` (`act35side_ex01`, 0/12), `6-14` (`main_06-12`, 0/12), `16-13` (`main_16-12`, 0/12), `SN-EX-6` (`act17side_ex06`, 1/13)
- [ ] **상위 미구현 장치 (g13 기준)**: `trap_211_cjgtow`(38), `trap_212_cjbtow`(38), `trap_286_tjgsd`(38), `trap_045_dublst`(37), `trap_146_dhdcr`(36), `trap_098_mire`(35), `trap_118_rockfl`(35), `trap_157_bounc2`(35), `trap_037_airsup`(33), `trap_283_ctlblk`(33)
- [ ] **고빈도 미구현 적 기믹 (g13 기준)**: `enemy_3001_upeopl`(36), `enemy_1567_pope`(33), `enemy_10079_mpmage_2`(33), `enemy_1517_xi`(32), `enemy_1104_lfkght_2`(29), `enemy_1548_ltniak`(28), `enemy_10027_vtsk`(27), `enemy_1559_vtlionk`(27), `enemy_1321_wdarft_2`(27), `enemy_1531_bbrain`(26)
- [ ] **잔여 미구현 룬 (g13 기준)**: `enemy_talent_blackb_mul`(15), `mainline14_enemy_sign_effect`(10), `enemy_skill_blackb_mul`(8), `cooperate_enemy_side_shared`(6), `enemy_talent_blackb_add`(6)

---

## P0 — 고영향 미구현/부분구현 이벤트·챕터 기믹 (실패 건수 상위)

- [ ] **벡터 브레이크스루 (`act1break` 215 fails · `act2break` 163 fails, 총 378 fails)**
  - [ ] `env_035_act1break_boss[hud]` 및 벡터 전용 거점/분대 버프 룬(`env_gbuff_new`, `cbuff_*`) 분석 및 반영
  - [ ] 주요 누수 적(`강력한 필드무스`, `머드락의 거대 석상`, `나이트 영지 칩거자`, `궤핵의 집양자`) 원인 분석 및 보완
- [ ] **쉐라그 눈사태 심화 (`act46side`, `env_037_act46side`, 55.0%)**
  - [x] 성녀상(`trap_265_xdice1`) 금지구역 진입/배치에 따른 눈사태 경보 게이지 및 자동 눈사태 발동(`enemy_avalanche_damage`, `char_avalanche_damage_fail/success`, `char_sp`)
  - [x] 고지대 충돌 추가 대미지(`눈의 아이`, `눈의 악동`, `협곡 눈정령`) 및 `trap_264_xdplat` 플랫폼 상호작용
  - [x] `큰 뿔의 루울` 각력 대결(차지 넉백/기절) 및 `동굴 눈정령` 고지대 착륙 메커니즘
  - [x] **(g7)** 트루 대미지 전환, 적 밀치기, 아군 후방 빈 칸 기반 `c_ok`/`c_fail`, `xdmac2`(잠금)/`xdmac3`(차폐) 분리
  - [ ] 남은 누수(`눈의 악동`, `협곡 눈정령`, `빙설을 두른 소녀`) 및 `xdseal` 눈덩이 흡수 정교화
- [ ] **제14장 활성 오리지늄 폭풍 심화 (`main_14` 61.1% · `tough_14` 45.3%)**
  - [x] `영혼의 소용돌이`(`enemy_1428_lrsoul`) 흡수(`lrwzrd`/`lrmzrd`/`lrtsia`/`trap_159_lrcore`) 및 `enemy_1420_lrmm`/`enemy_1421_lrchld` 오라·오염·정화
  - [ ] 남은 누수(`살카즈 부패의 선봉`, `악성 분진 원석충` 폭풍 증폭 연계) 정교화
- [ ] **화산/온천 증기 심화 (`act27side`, `env_007_act27side`, 55.7%)**
  - [x] 분홍 증기(1회 생성 폭발·원소손상, 적 강화) / 하얀 증기(아군 보호·피감) 타일 상태 관리
  - [x] 경관 분수(`trap_122_stmpq`) 주변 증기 면역 + 하얀 증기 생성, 탄산수 병(`trap_123_stmbot`) 격파 시 하얀 증기 생성
  - [ ] 양 조합('젠가')·`온천 '방랑자'` 은신/증기 및 `돌리` 보스 메커니즘 보완
- [ ] **론 트레일 심화 (`act25side`, `trap_121_gractrl`, 63.8%)**
  - [x] 행성 파편(`enemy_1334_ristar`) 슬라이딩 중 경로상 적 충돌 대미지/기절 및 주변 4칸 아군에 의한 파편 추진
  - [x] **(g8)** 직교 아군 추진 시 중력 방향 연쇄 슬라이딩(`ex01` **0/20 → 4/20**) 및 `'교차로'`(`enemy_1331_cbsisy*`) 인접 파편 밀치기(`ex06` **0/15 → 11/15**)
  - [ ] 남은 `ex01`/`ex07` 초반 누수(`고급 군용 사냥개`) 정교화
- [ ] **카르네발레 심화 (`act38side`, `env_020_act38side`, 44.8%)**
  - [x] 도화선(`tile_cnvfuse`, `tile_cnvfuse_fbd`) 실제 연소 시간 기반 광란의 시간 트리거(고정 `20s` 대체) 및 `trap_186_cnvfwks` 주기적 범위 마법 대미지
  - [x] `퍼레이드 간식 카트`(`enemy_10037_cnvpcar*`) 저지 시 자폭 및 소각 손상
  - [ ] `'카르네발레 주인공'` 보스 기믹 정교화
- [ ] **스툴티페라 나비스 심화 (`act17side`, `trap_061_creep`, 107 fails / 63.7%)**
  - [x] **(g7)** 명흔(`tile_creep`/`tile_creepf`) `mode=0/1` 구분, 주기적 동적 확산, `spreads_creep_on_death`, 성도의 손(`trap_060_bouncy`) 제거 연동
  - [x] **(g9)** `trap_061_creep` 등록 및 `mode=0` 전체 활성화 오판 버그 수정 (`act17side` **64.2% → 68.1%, +3.9%**), `'신탁 도살자'`(`enemy_1529_dsdevr`) `swallow` 처리
  - [ ] 소형 핸디(Little Handy) 모듈 효과 및 `부영양의 포식자`/`폭주자` 신경손상 정교화
- [ ] **아츠/토둔 이벤트 심화 (`act44side`, 61.3%)**
  - [x] `trap_252_pckstp`('천명 내습') 및 `tile_bnspck_road` 지형/은총·`ymghol`/`ymgds`/`ymgsld` 기믹 구현
  - [ ] 남은 `토둔 종사`·`어떤 운명` 물리 바운스 정교화
- [ ] **라테라노/수면 이벤트 심화 (`act42side`, 65.2%)**
  - [x] `tile_sleep_road` / `tile_sleep_wall`, `trap_235_hlnpcm`, `trap_237_hlnpcb`, `defense_buff_add_if_cancelable_buff[enemy]` 반영
  - [x] **(g7)** `enemy_10088_hlsnip*` 탄약 제한 및 제자리 장전(침묵 시 정지)
  - [ ] `'성도'` 보스 및 탄약 탈취(`enemy_10084_hlegle`) 정교화
- [ ] **제16장 광부 유격대 심화 (`main_16`, 59.3%)**
  - [x] 은폐 갱도(`trap_270_spawnp`)에서 주기적 `광부 유격대` 소환 및 적(`군단 잠입병`/`유령병`, `포트브레이커`) 교전/저지 구현
  - [x] 오염 시설(`trap_271_fowstn`) 오염 범위 효과
  - [x] **(g7)** 광부 유격대 메딕 치유 연계 (`MinerUnit.max_hp` 경고 해소; `main_16-09` 1건 후속 확인)
  - [ ] `포트브레이커` 유도탄 정교화
- [ ] **제15장 PRTS 시스템 (`main_15`, `env_v060_mainline15_prtsCtrl`, `tile_mpprts_enemy_born`, 104 fails / 54.8%)**
  - [x] **(g9)** PRTS 약화 패널(`trap_227_mpweak`), 호출 오브젝트(`enemy_10072_mpprhd` 비전투 제외) 및 `tile_mpprts_enemy_born` 등록
- [ ] **제12장 시야·밀정·코스트 상한 심화 (`main_12` 68.2% · `tough_12` 61.2%)**
  - [x] 노포트 평민/밀정 식별(평민 통과/확인 시 코스트 상한 증가, 밀정 첫 타격 `2×`) 및 `cbuff_max_cost` 동적 상한
  - [ ] `main_12-15`/`tough_12-15` `어긋난 살카즈 첩보관` 회귀(4건) 및 시야 시스템 정교화

---

## P1 — 중영향 이벤트 시스템, 특수 지형 & 장치

### 이벤트 시스템 (`env_system_new` / `env_gbuff_new`)
- [ ] `act31side` (`env_010_act31side_pollute`, `trap_139_dhtl` 조류 밸브, 94 fails / 64.1%): **(g7)** 청정 논밭 회복/초기 오염 도트/조건부 은신 및 밸브 등록 완료 — 동적 오염 확산·정화 및 천장-갑(`enemy_1398_dhdcr`) 각성 남음
- [ ] `act43side` (`env_031_act43side`, 86 fails / 48.5%): 카메라 존(`trap_247_crfilm`) 회전/다중 활성화 및 `'트라고디아'` 보스 페이즈 보완
- [ ] `act41side` (`env_026_act41side`, 96 fails / 51.8%): 이벤트 전용 환경 기믹 분석 및 구현
- [ ] `act49side` (`env_037_act49side_print_manager`, `tile_character`, `trap_287..295_zi*`, 91 fails / 51.3%): 활자/인쇄 타일 조합 버프
- [ ] `act29side` (`env_008_act29side_audio_type_switcher`, 81 fails): 음율/화음 모드 전환 기믹
- [ ] `act33side` (`env_012_act33side`, 74 fails): 바벨(BB) 연결/체인 기믹
- [ ] `act48side` (`env_040_act48side`, 73 fails): 이벤트 전용 환경 기믹
- [ ] `act35side` (`env_017_act35side`, 71 fails): 이벤트 전용 환경 기믹
- [ ] `act14side` (브레이크 디 아이스, 100 fails / 42.2%): **(g7)** `trap_050_blizzard` 적 냉기/빙결+바람 밀치기·분산 쿨다운·`tile_icetur_*` 확장 완료 — 동적 빙결 타일 상호작용 심화 남음
- [ ] `act23side` (97 fails / 55.9%): 이벤트 전용 기믹 분석 및 구현
- [ ] `act47side` (`env_038_act47side`, 43 fails) / `act51side` (`env_044_act51side`, 40 fails) / `act50side` (`env_039_act50side`, 36 fails) / `act45side` (`env_034_act45side_light`, 32 fails) / `main_17` (`env_v073_mainline17_ctrl`, 21 fails)

### 특수 타일 & 장치
- [x] **(g7)** `tile_passable_wall` & `tile_stairs` 등록 및 `trap_103_ymdgct` 고저차 보정(`1.3×`/`0.7×`)
- [x] **(g7)** `tile_yinyang_wall` & `tile_yinyang_road` 등록, 음양 상극(`0.6×`/`1.4×`) 및 동색 저지 규칙 반영 (동적 색상 전환 심화 남음)
- [x] **(g7)** `tile_merope` & `tile_rarope` 등록
- [x] **(g9)** `trap_048_neonlamp` / `trap_049_candle` / `night_map_default`: 네온 램프/등불/아군 전방 시야 각성 Python↔Rust 패리티 구현
- [x] **(g7)** `trap_103_ymdgct` (지형 대미지 제어 → `terrain_dmg_ctrl`)
- [x] `trap_097_hstone` (방호벽 바리케이드 → `shelter`)
- [x] `trap_020_roadblock` (도로 장애물 → `crate`) & `trap_272_nomstn` (차단암벽 → `crate`)
- [ ] `trap_080_garage` / `trap_081_turngear` (`act20side` 111 fails): 자율차 연속 주행·업그레이드 파츠·충돌 판정 정교화 (g5에서 `-1` 회귀 원인 포함 점검)
- [x] **(g9)** `trap_046_oxygen` & `trap_040_canoe` (`act12side` **56.0% → 59.8%, +3.8% / 회귀 0**): 심해/만조 침식 대미지 차단 및 `trap_042_tidectrl` 지속시간 파싱 완료

### 미구현 룬 (Runes)
- [x] `enemy_talent_blackb_add` & `enemy_talent_blackb_mul` 일반화 (`damage_reduction`, `ep_damage_ratio`, `drown_dps`, `heal_scale`, `move_speed`, `defense`, `magic_resistance`, `range_radius`, `barrier_hp`, `death_spawn_count`, `summon_count`, `blink_dist`, `cooldown`)
- [x] `enemy_skill_blackb_mul` 일반화
- [x] **(g9)** `enemy_dynamic_ability_new` 확장 (`invisible`, 상태이상 면역, `unbalancedimmue`/`shiftimmue`, `unblockable`, `camouflage`)
- [x] `env_gbuff_new` & `env_gbuff_new_with_verify` 공통 버프 파서 (`defense_buff_add_if_cancelable_buff[enemy]`, `mainline16_enemy_target_free`, `act45side_*`, 일반 스탯 보정)

---

## P2 — Clean Static Core & 오퍼레이터/보스 정밀화 (목표: 72.2% → 82~85%)

### 상위 실패 Clean 스테이지 / 보스
- [ ] `CV-EX-6` (`act28side_ex06`, 15/18 fails): `복사에너지 원석충 α` 자폭/방사능 기믹
- [ ] `WD-EX-3` (`act18d0_ex03`, 13/14 fails): 초반 사냥개 러시 및 황제의 칼날 국토(연기)
- [ ] `7-18` (`main_07-16`, 12/14 fails): `패트리어트` 1/2페이즈 스펙·지뢰 타이밍·투창 타겟팅
- [ ] `6-5` / `6-11` (`main_06`, 132 fails): `폭주한 숙주 투척병`, `프로스트팽`, `눈의 악마 소대` 냉기/빙결 밸런스
- [ ] `IW-EX-5` (`act15side_ex05`, 12/18 fails, avg kill 90.4%): `탕황` 일시 은신 및 `철제 등잔` 타수 처리
- [ ] `DM-EX-5` (`act9d0_ex05`, 11/13 fails): 보초/휴면 경보 타이밍 정교화
- [ ] `9-14` (`main_09-12`, 11/14 fails): 석주 붕괴 방향/타이밍 및 굴절 적 처리
- [ ] `MN-EX-8` (`act13d5_ex08`, 11/16 fails) & `TW-S-1` (`act11d0_s01`, 10/10 fails, `머드락의 거대 석상`)

### 저재현 핵심 오퍼레이터 (`Clean Static Core`, `n >= 15`)
- [ ] `char_322_lmlee#S3` (리 S3, 27.3%): 넉백/도발/상태이상 반사 및 코스트 소모 로직
- [ ] `char_1013_chen2#S3` (수첸 S3, 44.8%): 탄약·연타·방깎·둔화 장판 정밀화
- [ ] `char_4064_mlynar#S3` (무에나 S3, 46.5%): 해방자 충전·트루 추가딜·도발/반사
- [ ] `char_002_amiya#S2` (아미야 S2, 47.4%) / `char_172_svrash#S3` (실버애쉬 S3, 50.5%)
- [ ] `char_350_surtr#S3` (수르트 S3, 52.5%): HP 감소 곡선·불사 8초·마저 무시
- [ ] `char_134_ifrit#S2` (이프리트 S2, 54.6%) / `char_437_mizuki#S1` (미즈키 S1, 54.2%) / `char_4065_judge#S3` (페넌스 S3, 55.0%) / `char_1012_skadi2#S2` (스카디2 S2, 59.5%)

---

## P3 — 강화학습(RL) 환경 완성 조건

- [ ] **Negative / Precision 테스트 스위트 구축** (Reward Hacking 방지: 불법 배치, 대공 누락, 힐러 없는 원소/지속딜, 저지 불가 누수 등 의도적 실패 케이스 95%+ 실패 판정 검증)
- [ ] **RL 학습용 고신뢰 스테이지 커리큘럼 필터 정의** (Clean Static Core + 구현 완료 이벤트 풀)
- [ ] **Domain Randomization 옵션 추가** (적 HP/ATK ±5~10%, 스폰/스킬 타이밍 ±0.4s 노이즈)
- [ ] *(선택, 80%+ 달성 후)* 고정밀 틱(`dt = 0.05~0.10s`) 및 느린 투사체 비행/오퍼레이터별 선딜 정밀화 검토
