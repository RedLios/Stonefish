- 모델 개선: 최근 대량의 데이터가 확보되었으므로 이제 남은 것은 테스트와 벤치마킹이 될 것 같음
- 맵 뷰어에 내장된 시뮬레이터 개선

---

# 시뮬레이터 기믹 구현 TODO 체크리스트

> 기준 벤치마크: `records/zoot_full_actions.jsonl` (`n = 15,775`, 1,855개 스테이지, `--dt 0.20 --no-camp --realistic-roster --max-per-stage 10`)
> - **현재 (`g8`)**: Overall Clear **65.69%** (10,362/15,775, `g7` 62.47% → **+3.22% / +508 clears**, `F→T +522 / T→F -14`) · 3★ **54.00%** (8,518, **+3.72% / +587**) · Clean Static Core(`n = 5,199`) **72.98%** (3,794/5,199, `g7` 69.69% → **+3.29% / +171**, Normal **76.2%** / CM **59.4%**) · Orig Clean Core(`n = 2,464` vs `g6`) **73.86%** (`g6` 72.81% / `g7` 70.58% → **+3.29% / +81**, `F→T +82 / T→F -1`)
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
- [x] **(g8)** 론 트레일(`act25side`, **52.6% → 63.8%, +34**) 행성 파편(`enemy_1334_ristar`) 직교 아군 추진 시 중력 연쇄 슬라이딩(`act25side_ex01` **0.0% → 20.0%**) 및 `'교차로'`(`enemy_1331_cbsisy*`) 인접 파편 밀치기(`act25side_ex06` **0.0% → 73.3%, +11**)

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
  - [ ] PRTS 호출/약화 패널(`enemy_10072_mpprhd`, `enemy_10082_mpweak`) 및 `tile_mpprts_enemy_born` 동적 스폰 기믹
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
- [ ] `trap_048_neonlamp` (111 fails): 네온 램프 주변 4칸 시야(니어 라이트 어둠/시야 시스템)
- [x] **(g7)** `trap_103_ymdgct` (지형 대미지 제어 → `terrain_dmg_ctrl`)
- [x] `trap_097_hstone` (방호벽 바리케이드 → `shelter`)
- [x] `trap_020_roadblock` (도로 장애물 → `crate`) & `trap_272_nomstn` (차단암벽 → `crate`)
- [ ] `trap_080_garage` / `trap_081_turngear` (`act20side` 111 fails): 자율차 연속 주행·업그레이드 파츠·충돌 판정 정교화 (g5에서 `-1` 회귀 원인 포함 점검)
- [ ] `trap_046_oxygen` (`act12side` 100 fails): 심해 만조 시 방수 코팅 위 침식 대미지 완전 차단 및 적 익사 연계 점검

### 미구현 룬 (Runes)
- [x] `enemy_talent_blackb_add` & `enemy_talent_blackb_mul` 일반화 (`damage_reduction`, `ep_damage_ratio`, `drown_dps`, `heal_scale`, `move_speed`, `defense`, `magic_resistance`, `range_radius`, `barrier_hp`, `death_spawn_count`, `summon_count`, `blink_dist`, `cooldown`)
- [x] `enemy_skill_blackb_mul` 일반화
- [ ] `enemy_dynamic_ability_new` (132 fails) 주요 동적 어빌리티 매핑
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
