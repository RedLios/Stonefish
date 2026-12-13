# Stonefish

Stonefish는 비디오게임 '명일방주'의 전술을 분석, 제안하는 엔진입니다.

이 엔진에서는 다양한 gui와 기능을 제공합니다.

또한 이 엔진의 가동에 필요한 모든 게임 데이터는 미리 파싱되어 정리된 외부 레포지토리를 통해 다운로드 받습니다.
해당 레포지토리를 운영중이며, 그 기반이 되는 데이터 파서의 개발에 참여해주신 모든 분들께 감사의 뜻을 전합니다.
- [`ArknightsAssets/ArknightsGamedata`](https://github.com/ArknightsAssets/ArknightsGamedata) (게임 데이터 테이블)
- [`ZOOT-Plus/zoot-plus-store`](https://github.com/ZOOT-Plus/zoot-plus-store) / [`zoot.plus`](https://zoot.plus) 및 모든 MAA 作业(작전) 작성자 여러분 (클리어 기록 데이터 — [ZOOT-Plus/ZootPlusBackend#250](https://github.com/ZOOT-Plus/ZootPlusBackend/issues/250)의 허가 하에 로컬 캐시로만 활용하며 원본 파일은 재배포하지 않습니다)


# (미구현)Stonefish_roguelike
Stonefish_roguelike의 목표는 명일방주의 '통합전략' 컨텐츠 영상을 토대로
게임의 진행 상황 및, 각 퍼크가 제공하는 버프들을 분석하여 이를 토대로한 각종 분석을 제공하는 것입니다.

화면의 분석을 위해 영상의 프레임을 추출하고, 이를 토대로 게임의 진행 상황을 분석합니다.
이 과정에서 FFmpeg 라이브러리를 사용하여 영상의 프레임을 추출합니다.

(과한 저장공간 리소스 사용 방지를 위해 분석과 타임스탬프 추출 등의 작업을 마치면 추출한 프레임을 자동으로 삭제합니다.)

# 사용법

 - 현재 이 프로젝트는 개발 진행 중입니다.

## 오퍼레이터 데이터 동기화 및 스탯 유사도 분석

외부 레포지토리를 통째로 클론하지 않고, `gamedata.lock.json`에 업스트림 커밋 SHA를 고정하여 필요한 JSON 테이블(`character_table.json`, `range_table.json`, `skill_table.json`, `uniequip_table.json`, `battle_equip_table.json`)만 선택적으로 다운로드합니다. 기본 데이터 서버는 한국 서버(`kr`)입니다.

### 아키텍처
```text
Stonefish-main/
├── gamedata.lock.json              # 업스트림 커밋 SHA, 서버(kr), 파일 해시 고정
├── data/                           # (.gitignore) 로컬 원본 JSON 캐시
├── artifacts/                      # 전처리된 오퍼레이터·로드아웃 벡터 (operators.json, vectors.npz, loadouts.npz)
├── src/
│   ├── sync.py                     # 커밋 SHA 조회 및 필요한 JSON만 선택 다운로드
│   ├── models.py                   # Pydantic 내부 표준 스키마 (오퍼레이터·스킬·토큰·재능·모듈)
│   ├── parser.py                   # 원본 JSON -> OperatorStats / SkillModifiers / TokenSummary 어댑터
│   ├── combat.py                   # 검증된 명일방주 피해 공식, 평시/활성 분리, 5종 스킬 사이클 및 소환물/함정 계산
│   ├── skill_overrides.py          # 재능+스킬 결합 고유 메커니즘(왕 S3·링 S3·로고스 S2 등) 선언적 보정 테이블
│   ├── loadout.py                  # (오퍼레이터 × 장착 스킬) 단위 5축 독립 벡터 및 유사도 엔진
│   ├── vectorizer.py               # 2단계 그룹 정규화 벡터 빌더
│   ├── similarity.py               # 오퍼레이터 단위 유사도 탐색 및 비교
│   ├── surface.py                  # E0/E1/E2 레벨×신뢰도 육성 면·점 매칭 엔진
│   ├── gui.py / gui_search.py      # PyQt5 데스크톱 GUI (한글 초성 검색 · 실시간 가중치 · 실전 전투 계산기)
│   └── main.py                     # 통합 CLI 진입점
├── tests/
│   └── test_data_integrity.py      # 스키마·전투 공식·세부직군 특성·소환물/함정·특수 메커니즘 회귀 테스트
└── .github/workflows/
    └── sync-gamedata.yml           # 매일 자동 동기화 -> 벡터 재빌드 -> 테스트 -> PR
```

### 빠른 시작
```bash
# 1. 데이터 파이프라인 의존성 설치
pip install -r requirements-data.txt

# 2. 고정된 커밋 기준으로 게임 데이터 다운로드 (다중 서버 병행 캐시 및 즉시 전환 지원)
python -m src.main sync
# 중국 서버(cn) 등 추가 서버 데이터를 함께 받아두고 필요할 때 전환:
python -m src.main sync --add-server cn
python -m src.main switch-server cn    # CN 서버로 전환 및 아티팩트 재빌드
python -m src.main switch-server kr    # KR 서버로 복귀
# (최신 업스트림 커밋으로 갱신하려면: python -m src.main sync --update-lock)

# 3. 오퍼레이터 스탯 파싱 및 벡터 아티팩트 생성
python -m src.main build

# 4. 로드아웃(오퍼×스킬) 유사도 / 실전 전투 비교 / 육성 면·점 매칭 / 세부 정보 조회
python -m src.main loadout 실버애쉬 --skill 2 --top-k 8
python -m src.main loadout 실버애쉬 --skill 3 --top-k 8
python -m src.main combat 실버애쉬 수르트 --skill-a 3 --skill-b 3 --enemy-def 500 --enemy-res 30
python -m src.main detail 실버애쉬
python -m src.main surface 실버애쉬 --top-k 10
python -m src.main match 실버애쉬 --phase 1 --level 50 --trust 50 --top-k 10
python -m src.main info

# 5. PyQt5 데스크톱 GUI 실행 (실시간 가중치 실험 & 1:1 비교)
# Windows에서는 프로젝트 루트의 run_gui.bat 더블클릭으로도 실행 가능
python -m src.main gui

# 6. 데이터 정합성 테스트 실행
pytest tests/test_data_integrity.py -v
```

### 클리어 기록 · 모델 · 평가 명령어
```bash
# MAA copilot 작전 JSON을 클리어 기록으로 가져오기 (같은 파일을 다시 가져오면 "중복 건너뜀")
python -m src.main copilot-import copilot_1-7.json
# 편성·배치를 MAA copilot JSON으로 내보내기 (오퍼레이터 이름 또는 char_id, 정예화 2 / 레벨 90 기본값)
python -m src.main copilot-export 1-7 --squad 두린#S0,char_124_kroos#S1 --place char_501_durin@3,4,0 -o out.json
# 오퍼레이터 이름 맵(artifacts/operator_names.json) 재생성 (copilot의 중국어 이름 해석용)
python -m src.main build-names
# 스코어보드: 스테이지 단위 교차검증 (Brier·log-loss·accuracy, recall@k)
python -m src.main eval --k 10 --json artifacts/scoreboard.json
# Simplex 모델: 체크포인트 조회 / 클리어 기록으로 학습 / 편성 하나 평가 / 물리 사전분포로 초기화
python -m src.main model-info
python -m src.main model-train --epochs 80
python -m src.main model-eval 1-7 --squad 두린#S0,켈시#S2:2:90
python -m src.main model-reset
```

> MAA 좌표: copilot의 `location` 규약은 공식 문서가 없어서 zoot.plus 작업 3,767개 배치로 확인했습니다.
> `[x, y] = [열, 위에서부터의 행]` (Stonefish의 행 0 = 맵 상단)이며, 이 규약일 때 98.9%가 배치 가능 타일에 놓입니다.

# 기여

이 프로젝트에 기여하고 싶은 분은 문제점을 발견하시면 알려주세요.
프로젝트 관리자의 연락처는 아래와 같습니다.

Discord: `redlios`
Email: redlios09@gmail.com

혹은 소통용 서버에 참여하셔도 됩니다 `https://discord.gg/WjNDgHw3ub`
