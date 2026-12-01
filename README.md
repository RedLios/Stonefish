# Stonefish

Stonefish는 비디오게임 '명일방주'의 전술을 분석, 제안하는 엔진입니다.

이 엔진에서는 다양한 gui와 기능을 제공합니다.


# Stonefish_roguelike
Stonefish_roguelike의 목표는 명일방주의 '통합전략' 컨텐츠 영상을 토대로
게임의 진행 상황 및, 각 퍼크가 제공하는 버프들을 분석하여 이를 토대로한 각종 분석을 제공하는 것입니다.

화면의 분석을 위해 영상의 프레임을 추출하고, 이를 토대로 게임의 진행 상황을 분석합니다.
이 과정에서 FFmpeg 라이브러리를 사용하여 영상의 프레임을 추출합니다.

또한 분석과 타임스탬프 추출 등의 작업을 마치면 추출한 프레임을 자동으로 삭제합니다.

# 사용법

 - 현재 이 프로젝트는 개발 진행 중입니다.

## 오퍼레이터 데이터 동기화 및 스탯 유사도 분석

외부 레포지토리([`ArknightsAssets/ArknightsGamedata`](https://github.com/ArknightsAssets/ArknightsGamedata))를 통째로 클론하지 않고, `gamedata.lock.json`에 업스트림 커밋 SHA를 고정하여 필요한 JSON 테이블(`character_table.json`, `range_table.json`, `uniequip_table.json`, `battle_equip_table.json`)만 선택적으로 다운로드합니다. 기본 데이터 서버는 한국 서버(`kr`)입니다.

### 아키텍처
```text
Stonefish-main/
├── gamedata.lock.json              # 업스트림 커밋 SHA, 서버(kr), 파일 해시 고정
├── data/                           # (.gitignore) 로컬 원본 JSON 캐시
├── artifacts/                      # 전처리된 경량 오퍼레이터 데이터 및 스탯 벡터
├── src/
│   ├── sync.py                     # 커밋 SHA 조회 및 필요한 JSON만 선택 다운로드
│   ├── models.py                   # Pydantic 기반 내부 표준 스키마 및 범위 검증
│   ├── parser.py                   # 원본 JSON -> OperatorStats 어댑터
│   ├── vectorizer.py               # 스탯 표준화·가중치 적용·L2 정규화 벡터 생성
│   ├── similarity.py               # 코사인 유사도 기반 Top-K 탐색 및 스탯 비교
│   └── main.py                     # 통합 CLI 진입점
├── tests/
│   └── test_data_integrity.py      # 스키마·Lock·벡터 정합성 검증 테스트
└── .github/workflows/
    └── sync-gamedata.yml           # 매일 자동 동기화 -> 벡터 재빌드 -> 테스트 -> PR
```

### 빠른 시작
```bash
# 1. 데이터 파이프라인 의존성 설치
pip install -r requirements-data.txt

# 2. 고정된 커밋 기준으로 한국 서버(kr) 게임 데이터 다운로드
python -m src.main sync
# (최신 업스트림 커밋으로 갱신하려면: python -m src.main sync --update-lock)

# 3. 오퍼레이터 스탯 파싱 및 벡터 아티팩트 생성
python -m src.main build

# 4. 유사 오퍼레이터 검색 / 스킬·킷 검색 / 육성 면·점 매칭 / 세부 정보 조회
python -m src.main similar 실버애쉬 --top-k 10
python -m src.main similar 수르트 --mode kit --top-k 8
python -m src.main detail 실버애쉬
python -m src.main surface 실버애쉬 --top-k 10
python -m src.main match 실버애쉬 --phase 1 --level 50 --trust 50 --top-k 10
python -m src.main compare 실버애쉬 수르트
python -m src.main info

# 5. PyQt5 데스크톱 GUI 실행 (실시간 가중치 실험 & 1:1 비교)
python -m src.main gui

# 6. 단독 실행 파일(dist/Stonefish.exe) 빌드
python build_exe.py

# 7. 데이터 정합성 테스트 실행
pytest tests/test_data_integrity.py -v
```

# 기여

이 프로젝트에 기여하고 싶은 분은 문제점을 발견하시면 알려주세요.
프로젝트 관리자의 연락처는 아래와 같습니다.

Discord: redlios
Email: redlios09@gmail.com
