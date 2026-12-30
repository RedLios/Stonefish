- 모델 개선: 최근 대량의 데이터가 확보되었으므로 이제 남은 것은 테스트와 벤치마킹이 될 것 같음
- 맵 뷰어에 내장된 시뮬레이터 개선

---

# 시뮬레이터 기믹 구현 TODO 체크리스트

> 기준 벤치마크:
> - **최신 전체 기준 (`eb5ff3d` 재측정, `records/zoot_full_actions.jsonl`, `n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)**: Overall Clear **68.52%** (`10,809/15,775`, `g13` 68.34% → **+0.18pp / +28 clears**) · 3★ **56.58%** (`8,926`, **+0.24pp / +39**) · AvgKill **79.83%** (**+0.18pp**) · Clean Non-Camp **n = 10,463** (**68.85%**, 3★ **57.40%**) · Gimmick Non-Camp **n = 5,312** (**67.87%**, 3★ **54.97%**) · Clean Static Core **n = 9,341** (**72.27%**, `6,751/9,341`, Normal **74.83%** / CM **60.21%**, 3★ **60.70%**) · Failure Modes(전체): `unsupported_gimmick` **1,689** · `dps_or_block_leak` **985** · `frontline_collapse` **983** · `early_dp_or_rush` **775** · `redeploy_script` **496** · `timeout` **38** (Clean Static Core 13건) · Skipped: `uncached_stage` **1,107** (`act1~4bossrush` 915, `act14~16mini` 190) · `missing_char` **430** (CN 신규 10인) · `camp_*` 제외 **2,272** (35/35 로컬 캐시 보유)
> - **RL 목표선**: Overall Clear **75~78%** · Clean Static Core **82~85%** + Negative/Precision 테스트 구축
> - **완료 기믹 및 이전 벤치마크 이력 (`g1`~`g13`)**: [docs/completed-gimmicks.md](docs/completed-gimmicks.md)

---

## `g14` 우선 과제 (다음 고ROI 타깃)

### 1. 풀액션(`compile_full_action_episode_json`) 플레이어 트랩 배치·스킬 무음 드롭 해소 (`src/sim/native_bridge.py`)
- [ ] **`_card_specs` 확장 (현재 16종만 등록 → 9,900+건 배치 드롭, 이미 엔진 구현된 장치 포함)**: `trap_123_stmbot`(4,084, `act27side`), `trap_135_portlent`(1,798, `act29side`), `trap_138_winstone`(1,182), `trap_140_dhsb`(757, `act31side`), `trap_139_dhtl`(566, `act31side`), `trap_318_ubodst`(295), `trap_045_dublst`(251), `trap_016_peon`(238), `trap_173_slfrut`(222), `trap_286_tjgsd`(220), `trap_143_rnfcar`(148), `trap_009_battery`(118), `trap_181_sgray`(102), `trap_182_sglink`(101), `trap_100_mhlbmb`(93), `trap_006_antidr`(70), `trap_099_mhflsb`(67)
- [ ] **트랩 스킬 발동(`kind == "skill" and is_trap`) 확장 (현재 `trap_080_garage` 112건만 처리 → 2,100+건 드롭)**: `trap_126_outset`(644, 제13장 폭탄 기폭), `trap_008_farm`(218), `trap_117_ltstat`(142), `trap_048_neonlamp`(115), `trap_159_lrcore`(99), `trap_252_pckstp`(99), `trap_025_prison`(97), `trap_134_condtr`(84), `trap_211_cjgtow`(62), `trap_171_trpot`(54), `trap_100_mhlbmb`(35), `trap_033_sbomb`(34), `trap_237_hlnpcb`(29), `trap_227_mpweak`(21), `trap_270_spawnp`(20), `trap_184_vtarsn`(17)

### 2. 감사기(Audit) 정확도 및 False-Clean 마스킹 해소
- [ ] **`sim_to_real_audit.py` CM 감사 누락 수정**: `audit_stage_gimmicks(stage, lvl)` 호출 시 `challenge_mode=cm` 미전달 및 `stage_audits`의 `sid` 단일 키 캐싱 버그 수정 (현재 **31개 스테이지·141건·66 fails**의 CM 전용 미구현 룬이 Clean Static CM으로 오분류: `enemy_talent_blackb_add` 21, `global_squad_num_limit` 13, `enemy_skill_blackb_mul` 9, `enemy_talent_blackb_mul` 7, `cbuff_token_initial_cnt` 6, `global_token_cnt_add` 3, `enemy_talent_blackb_max` 3, `ebuff_talent_blackb_mul` 2)
- [ ] **Rust `engine.rs` no-op 장치 14종 실구현 또는 미구현 복원** (`rust/stonefish_sim/src/engine.rs` L8724–8766 & `src/sim/native_bridge.py`): `SUPPORTED_DEVICE_KINDS`에 등록만 되고 빈 arm(`=> {}`)인 `Valve`(`trap_139_dhtl`), `FateBumper`(`trap_253..254`), `MagicCircle`(`trap_064`), `WaterCannon`(`trap_041`), `PrtsWeak`(`trap_227`), `PortalEntry`/`PortalExit`(`trap_135..136`), `MujicaShadow`(`trap_249`), `ForestTree`(`trap_218..221`), `StageProp`(`trap_248`), `PrintType`(`trap_285..295`), `BombOutset`(`trap_126`), `SeaShell`(`trap_156`), `VendettaCtrl`(`trap_092`) 처리
- [ ] **`DeviceKind::Supply` 오매핑 분리**: 비보급 장치 15종(`trap_172..176`, `trap_316..318`, `trap_329`, `trap_273..282`)이 `Supply`(8000 HP/100 DEF 공격 가능 오브젝트)로 오매핑된 부분 분리
- [ ] **`battle_sim.py` 무음 `pass` 룬 복원 또는 실구현** (L460–473, L620–622, L662–663): `env_system_new` 8종(`env_038_act47side`, `env_044_act51side`, `env_039_act50side`, `env_v073_mainline17*`, `env_035_act1break_boss[hud]`, `env_v060_mainline15_prtsCtrl`, `env_005_mainline12_sightSystem`) 및 `char_skill_blackb_add`, `global_enemy_taunt_level_pow`, `char_talent_blackb_assign`, `strife_mode_feature`

### 3. CM 룬 파싱 누락 및 Normal↔CM 격차 해소 (Normal **74.83%** vs CM **60.21%**, `-14.6pp`)
- [ ] **`act16d5`(-75.0pp) / `act44side`(-59.1pp) / `act24side`(-58.5pp) / `act42side`(-57.1pp) / `act12side`(-56.8pp)** 격차 원인 점검
- [ ] **`char_attribute_mul` / `cbuff_attribute` 누락 속성 추가**: `attack_speed`·`magic_resistance`·`professionMask`/`buildableMask` 필터 반영 (`WR-EX-6` CM `attack_speed=0.5` 누락 등)
- [ ] **미지원 CM 룬 구현**: `global_squad_num_limit`, `cbuff_token_initial_cnt`, `global_token_cnt_add`, `enemy_talent_blackb_max`, `ebuff_talent_blackb_mul`, `env_gbuff_new(deploy_damage)`, `enemy_talent_blackb_add/mul` 잔여 키(`CircleShield.shield_add_rate` 등)

### 4. 잔여 타임아웃 38건 해소 (근본 원인별)
- [ ] **`BB-10` (5건)**: `enemy_1552_mmamiy` `bleeding` 지속 자해 미파싱
- [ ] **`FC-EX-8` (5건)**: `enemy_1536_ncrmcr` `chain_1/2`·`sacrifice_1/2` 미구현
- [ ] **`CR-EX-8` (5건)**: `enemy_1551_bolicp` + 폭발성 통(`trap_142_barrel`) 연동
- [ ] **`AD-EX-8` (2건)**: `'트라고디아'` 70% 피감/카메라존 연동
- [ ] **`TA-10` (2건)**: 쉐이 4부위(30~40만 HP) 연동/`break` 기믹
- [ ] **`M8-7` (2건)** 및 **`WR-EX-6` (`act16d5_ex06`) 하드모드(CM) 상자 회수 타이밍 정밀화**

### 5. 0%~15% Clean Static 핵심 스테이지 근본 원인 수정 (63개 스테이지 중 상위)
- [ ] `HS-S-4`/`HS-S-3` (`act31side_s04/s03`, 0/15, 0/12): `폭주한 천주 - 을형`(1 HP 비행 부착 공격) + `trap_139_dhtl`/`trap_140_dhsb` 드롭/no-op
- [ ] `AS-EX-1` (`act35side_ex01`, 0/12): `파손된 대형 그릇`(25,000 HP, `-625 HP/s`) 초반 누수 + `trap_181_sgray`/`trap_182_sglink` 배치 드롭
- [ ] `EA-EX-6` (`act41side_ex06`, 0/11): `'중점'`(`enemy_10071_ftprg_2_*`) 침입 포인트 위장·소환(`spawn_1..3`, `skill:born`) 미구현으로 초반 즉시 이동 누수
- [ ] `16-13` (`main_16-12`, 0/12): `'망핵'`(`enemy_10128_fearpj`) 접근 자폭(`BoomAura` 미파싱)·`m0shield`·`blockmcreep`
- [ ] `13-7` (`tough_13-06`, 0/10): `블러드 앰버`(`enemy_1367_dseed`) `blk=0` + `lp=1` 직행 누수 + `trap_126_outset`(644회) 수동 기폭 드롭/no-op
- [ ] `SS-EX-4`/`SS-6` (`act45side_ex04/06`, 1/12, 0/10): `울프의 실루엣`(`enemy_10109_mjcgst_2`) 달빛 무관 영구 `blk=0` 오파싱 + `깊게 잠든 어금니` `wakeup` 스킬 누락
- [ ] `PV-EX-8`/`PV-S-5`/`PV-9` (`act38side`, 0/10 each): `'카르네발레 주인공'` 초반 이동 누수
- [ ] `6-14`/`6-15`/`6-11`/`6-5`/`H6-4` (`main_06` 51.0%, `hard_06` 46.3%): `눈의 악마 소대`/`프로스트팽`/`쇄빙자` 빙결 추가딜(`atkup`)·냉기/빙결 밸런스 및 `폭주한 숙주 투척병`
- [ ] `SL-EX-5`/`SL-S-4` (`act27side`, 4/17, 0/11): `바람개비행사`/`노래방랑자` `bus`(젠가 탑승/비행) + `trap_123_stmbot`(4,084회) 배치 드롭
- [ ] `OS-S-5` (`act46side_s05`, 0/14), `CV-EX-6` (`act28side_ex06`, 3/18), `CW-EX-1` (`act25side_ex01`, 5/19), `MT-S-2`/`MT-S-3` (`act42side_s02/s03`, 2/15, 3/15, `reducecost`·`costmeleeattack`), `SN-EX-6`/`SN-S-3-A` (`act17side`, 1/13, 0/10, `부영양의 분출자` 명흔 전역 공격), `7-18` (2/14), `TW-S-1` (0/10), `BI-EX-4` (0/10), `14-11`/`14-12` (0/10 each)

### 6. 재배치 · 불법 타일 오판 · 특수 모드 처리
- [ ] **재배치 스크립트 (`has_redeploy_dup` 1,560건, 클리어율 42.1%, `redeploy_script` 실패 496건)**: 다중 재배치·토큰 재소환·스킬 타이밍 정합화 (`WR-EX-8` 18, `SN-EX-8` 14, `CW-S-4` 14, `R8-8` 14, `ZT-S-5` 13, `SL-S-5` 12)
- [ ] **불법 타일 오판 (`has_invalid_tile` 472건, 클리어율 30.1%)**: `tile_fence_bound`/`tile_character`/`tile_creep`/동적 배치 가능 타일(목교·카누·플랫폼) 배치 가능 판정 점검 (`BP-EX-5` 14, `TA-EX-3` 10, `OS-EX-6` 9, `IG-TR-1` 7)
- [ ] **특수 이벤트 모드**: `act5bossrush` (**2.4%**, 81/83 fails, 다중 페이즈/보스러시 전환), `act1multi`/`act2multi` (**34.4% / 21.9%**, 협동 모드), `act1halfidle` (**32.6%**)

### 7. 상위 미구현 장치 · 적 · 룬 (`eb5ff3d` 실측 기준)
- [ ] **상위 미구현 장치**: `trap_211_cjgtow`(38), `trap_212_cjbtow`(38), `trap_286_tjgsd`(38), `trap_146_dhdcr`(36), `trap_098_mire`(35), `trap_157_bounc2`(35), `trap_118_rockfl`(34), `trap_037_airsup`(33), `trap_283_ctlblk`(33), `trap_045_dublst`(33)
- [ ] **고빈도 미구현 적 기믹**: `enemy_3001_upeopl`(34), `enemy_1567_pope`(33), `enemy_10079_mpmage_2`(33), `enemy_1517_xi`(32), `enemy_1104_lfkght_2`(29), `enemy_1548_ltniak`(28), `enemy_10027_vtsk`(27), `enemy_1559_vtlionk`(27), `enemy_1321_wdarft_2`(27), `enemy_1531_bbrain`(26)
- [ ] **잔여 미구현 룬**: `enemy_talent_blackb_mul`(15), `mainline14_enemy_sign_effect`(10), `enemy_skill_blackb_mul`(8), `cooperate_enemy_side_shared`(6), `enemy_talent_blackb_add`(6)

---

## P0 — 고영향 미구현/부분구현 이벤트·챕터 기믹 (실패 건수 상위)

- [ ] **벡터 브레이크스루 (`act1break` 203 fails / 32.1% · `act2break` 141 fails / 48.0%, 총 344 fails)**
  - [ ] `env_035_act1break_boss[hud]` 및 벡터 전용 거점/분대 버프 룬(`env_gbuff_new`, `cbuff_*`) 분석 및 반영
  - [ ] 주요 누수 적(`강력한 필드무스`, `머드락의 거대 석상`, `나이트 영지 칩거자`, `궤핵의 집양자`) 원인 분석 및 보완
- [ ] **쉐라그 눈사태 심화 (`act46side`, `env_037_act46side`, 58.1%, 109 fails)**
  - [ ] 남은 누수(`눈의 악동`, `협곡 눈정령`, `빙설을 두른 소녀`) 및 `xdseal` 눈덩이 흡수 정교화
- [ ] **제14장 활성 오리지늄 폭풍 심화 (`main_14` 69.4% · `tough_14` 64.1%)**
  - [ ] 남은 누수(`살카즈 부패의 선봉`, `악성 분진 원석충` 폭풍 증폭 연계) 정교화
- [ ] **화산/온천 증기 심화 (`act27side`, `env_007_act27side`, 59.9%, 141 fails)**
  - [ ] 양 조합('젠가')·`온천 '방랑자'` 은신/증기 및 `돌리` 보스 메커니즘 보완
- [ ] **론 트레일 심화 (`act25side`, `trap_121_gractrl`, 65.1%, 106 fails)**
  - [ ] 남은 `ex01`/`ex07` 초반 누수(`고급 군용 사냥개`) 정교화
- [ ] **카르네발레 심화 (`act38side`, `env_020_act38side`, 45.2%, 131 fails)**
  - [ ] `'카르네발레 주인공'` 보스 기믹 정교화
- [ ] **스툴티페라 나비스 심화 (`act17side`, `trap_061_creep`, 83 fails / 71.9%)**
  - [ ] 소형 핸디(Little Handy) 모듈 효과 및 `부영양의 포식자`/`폭주자` 신경손상 정교화
- [ ] **아츠/토둔 이벤트 심화 (`act44side`, 56.4%, 98 fails)**
  - [ ] 남은 `토둔 종사`·`어떤 운명` 물리 바운스 정교화
- [ ] **라테라노/수면 이벤트 심화 (`act42side`, 68.6%, 90 fails)**
  - [ ] `'성도'` 보스 및 탄약 탈취(`enemy_10084_hlegle`) 정교화
- [ ] **제16장 광부 유격대 심화 (`main_16`, 58.6%, 70 fails)**
  - [ ] `포트브레이커` 유도탄 정교화
- [ ] **제15장 PRTS 시스템 (`main_15`, `env_v060_mainline15_prtsCtrl`, `tile_mpprts_enemy_born`, 73 fails / 61.4%)**
- [ ] **제12장 시야·밀정·코스트 상한 심화 (`main_12` 68.2% · `tough_12` 61.2%)**
  - [ ] `main_12-15`/`tough_12-15` `어긋난 살카즈 첩보관` 회귀(4건) 및 시야 시스템 정교화

---

## P1 — 중영향 이벤트 시스템, 특수 지형 & 장치

### 이벤트 시스템 (`env_system_new` / `env_gbuff_new`)
- [ ] `act31side` (`env_010_act31side_pollute`, `trap_139_dhtl` 조류 밸브, 82 fails / 68.7%): **(g7)** 청정 논밭 회복/초기 오염 도트/조건부 은신 및 밸브 등록 완료 — 동적 오염 확산·정화, `trap_139_dhtl`/`trap_140_dhsb` 플레이어 배치 연동 & `Valve` 실구현, `폭주한 천주 - 을형`·`천장-갑` 처리 남음
- [ ] `act43side` (`env_031_act43side`, 70 fails / 58.1%): **(g12)** `env_031_act43side` 1차 구현 — `StageProp` 실구현·카메라 존 회전/다중 활성화·`'트라고디아'` 보스 보완 남음
- [ ] `act41side` (`env_026_act41side`, 84 fails / 57.8%): **(g12)** `env_026_act41side` 1차 등록 — `ForestTree` 실구현 및 `'중점'` 위장/소환(`EA-EX-6` 0/11) 구현 남음
- [ ] `act49side` (`env_037_act49side_print_manager`, `tile_character`, `trap_287..295_zi*`, 88 fails / 52.9%): **(g12)** `env_037_act49side_print_manager` 1차 구현 — `PrintType` 실구현·활자 조합 버프·`쉐이` 4부위 보스(`TA-10` 타임아웃) 남음
- [ ] `act29side` (`env_008_act29side_audio_type_switcher`, 70 fails / 73.0%): **(g11)** 오디오 페이즈 구현 — `PortalEntry`/`PortalExit`(`trap_135_portlent` 1,798회 배치 드롭) 실구현 남음
- [ ] `act33side` (`env_012_act33side`, 70 fails / 74.2%): **(g12)** `env_012_act33side`·바벨 발리스타 구현 — `BB-10` `'아미야'` `bleeding` 타임아웃(5건) 남음
- [ ] `act48side` (`env_040_act48side`, 71 fails / 54.5%): **(g11)** 분수대 수조 구현 — 잔여 이벤트 기믹 심화 남음
- [ ] `act35side` (`env_017_act35side`, 54 fails / 79.0%): **(g12)** `env_017_act35side`·프리즘 구현 — `trap_181_sgray`/`trap_182_sglink` 플레이어 배치 연동 및 `AS-EX-1` `파손된 대형 그릇` 초반 누수 남음
- [ ] `act14side` (브레이크 디 아이스, 100 fails / 42.2%): **(g7)** `trap_050_blizzard` 적 냉기/빙결+바람 밀치기·분산 쿨다운·`tile_icetur_*` 확장 완료 — 동적 빙결 타일 상호작용 심화 남음
- [ ] `act23side` (97 fails / 55.9%): 이벤트 전용 기믹 분석 및 구현
- [ ] `act45side` (`env_034_act45side_light`, 36 fails / 78.8%): **(g12)** 회전 스포트라이트 구현 — `MujicaShadow` 실구현 및 `울프의 실루엣` 조건부 저지(`blk=0` 오파싱 수정)·`깊게 잠든 어금니` `wakeup` 남음
- [ ] `act47side` (`env_038_act47side`) / `act51side` (`env_044_act51side`) / `act50side` (`env_039_act50side`, 34 fails / 55.8%) / `main_17` (`env_v073_mainline17_ctrl`): **(g13)** `_parse_stage_runes`에서 `pass` 처리만 된 상태 — 실제 환경 기믹 구현 필요

### 특수 타일 & 장치
- [ ] `trap_080_garage` / `trap_081_turngear` (`act20side` 111 fails): 자율차 연속 주행·업그레이드 파츠·충돌 판정 정교화 (g5에서 `-1` 회귀 원인 포함 점검)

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

### 저재현 핵심 오퍼레이터 (`Clean Static Core`, `n >= 15`, `eb5ff3d` 실측 기준)
- [ ] `char_4116_blkkgt#S3` (데겐블레허 S3, 33.3%, 10/15) / `char_1045_svash2#S2` (실버애쉬 더 레인프로스트 S2, 33.3%, 10/15, 토큰 연동)
- [ ] `char_206_gnosis#S1` (노시스 S1, 38.9%, 11/18) / `char_1016_agoat2#S3` (에이야퍄들라 더 크비트 아스카 S3, 41.2%, 10/17)
- [ ] `char_4064_mlynar#S3` (무에나 S3, 46.0%, **107/198 fails** — 최다 실패 기여)
- [ ] `char_1044_hsgma2#S2` (호시구마 더 브리처 S2, 46.5%, 46/86)
- [ ] `char_4182_oblvns#S3/#S1` (토가와 사키코 S3 46.7%, 8/15 / S1 49.2%, 32/63) / `char_4186_tmoris#S1` (야하타 우미리 S1, 46.9%, 34/64)
- [ ] `char_4080_lin#S1` (린 S1, 47.4%, 10/19) / `char_2025_shu#S3` (슈 S3, 47.6%, 22/42) / `char_017_huang#S1` (블레이즈 S1, 47.6%, 11/21)
- [ ] `char_322_lmlee#S3` (리 S3, 52.2%, 22/46) / `char_4179_monstr#S1` (Mon3tr S1, 52.4%, 10/21) / `char_002_amiya#S2` (아미야 S2, 52.6%, 27/57) / `char_172_svrash#S3` (실버애쉬 S3, 53.6%, **91/196 fails**) / `char_1042_phatm2#S1` (트라고디아 S1, 54.9%, 23/51)

### 정적 스킬 감사(`skill_audit`) 미파싱 스킬 20종 및 소환수/토큰 정밀화
- [ ] **`ZERO_PARSED_EFFECT` (14종)**: `char_4179_monstr#S2`, `char_4184_dolris#S1`, `char_4222_taraxa#S2`, `char_248_mgllan#S1`, `char_118_yuki#S1`, `char_302_glaze#S1`, `char_378_asbest#S1`, `char_411_tomimi#S2`, `char_4142_laios#S1`, `char_265_sophia#S1`, `char_308_swire#S1`, `char_101_sora#S1`, `char_110_deepcl#S2`, `char_282_catap#S1`
- [ ] **`PASSIVE_ZERO_PARSED_EFFECT` (6종)**: `char_1033_swire2#S2`, `char_4162_cathy#S1`, `char_215_mantic#S1`, `char_145_prove#S1`, `char_137_brownb#S1`, `char_242_otter#S1`
- [ ] **소환수/토큰 정밀화**: `링 S3`(토큰 배치 11,351회, Clean Static 최다 격파 아군 **1위 62회**), `char_2027_wang`(1,362회), `char_1042_phatm2`(941회), `char_4179_monstr`(302회), `char_1045_svash2`(286회), 함정술사(`char_4048_doroth`/`char_4123_ela`/`char_451_robin`), `char_4195_radian`

---

## 기타 개선사항 (데이터 커버리지 · 감사 · 패리티)

- [ ] **CN 신규 오퍼레이터 10인 아티팩트 동기화 (`missing_char` 430건 해소)**: `data/cn/gamedata/excel/character_table.json`에 이미 존재하나 `artifacts/operators.json`에 누락된 10인(`char_4217_makoto`, `char_1015_aglna2`, `char_4247_oxi`, `char_4230_mcnist`, `char_4244_tocka`, `char_4231_clemnt`, `char_4235_thumpy`, `char_4237_jcinta`, `char_4229_aphris`, `char_4246_dminon`) 빌드 반영
- [ ] **미캐시 스테이지 맵 데이터 확보 (`uncached_stage` 1,107건)**: `act1~4bossrush`(915건), `act14~16mini`(190건)
- [ ] **섬멸전(`camp_*`, 2,272건, 35/35 로컬 캐시 보유) 별도 벤치마크 트랙 추가**: 현재 `--no-camp`로 전면 제외되어 검증 사각지대
- [ ] **Python↔Rust 패리티 및 감사 정교화**: `battle_sim.py`와 `engine.rs` 간 단일-엔진 전용 분기 정리(`enemy_10144_xdelk` vs `enemy_1313_wdfmr` 등), `NORMAL` 등급 적의 고빈도 미구현 스킬(`wakeup` 등)을 소프트 경고에만 묻지 않도록 벤치마크 리포트에 별도 집계 추가

---

## P3 — 강화학습(RL) 환경 완성 조건

- [ ] **Negative / Precision 테스트 스위트 구축** (Reward Hacking 방지: 불법 배치, 대공 누락, 힐러 없는 원소/지속딜, 저지 불가 누수 등 의도적 실패 케이스 95%+ 실패 판정 검증)
- [ ] **RL 학습용 고신뢰 스테이지 커리큘럼 필터 정의** (Clean Static Core + 구현 완료 이벤트 풀)
- [ ] **Domain Randomization 옵션 추가** (적 HP/ATK ±5~10%, 스폰/스킬 타이밍 ±0.4s 노이즈)
- [ ] *(선택, 80%+ 달성 후)* 고정밀 틱(`dt = 0.05~0.10s`) 및 느린 투사체 비행/오퍼레이터별 선딜 정밀화 검토
