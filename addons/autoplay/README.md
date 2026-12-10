# Stonefish AutoPlay Addon (Optional)

이 폴더는 Stonefish 본체(`src/`)와 완전히 분리된 **선택형 에뮬레이터(ADB) 자동 실행 애드온**입니다.

## Safe 버전과의 차이

* **Stonefish Safe 버전 (일반 유저 권장)**: 이 `addons/autoplay/` 폴더를 **제외**하고 배포합니다. Safe 버전에는 게임에 입력을 보내는 코드가 전혀 포함되지 않으며, `adb-check` · `auto-run` 커맨드도 등록되지 않습니다.
* **AutoPlay 애드온 포함 버전 (선택)**: 이 폴더가 존재할 때만 `src/main.py`가 `adb-check` · `auto-run` 서브커맨드를 동적으로 활성화합니다.

## 주의 및 면책 고지

* 본 애드온은 클라이언트 바이너리·메모리·네트워크 패킷을 변조하지 않고 ADB 화면 캡처 및 터치 입력만 사용합니다.
* 다만 **외부 자동화 도구 사용은 게임사(Yostar / Hypergryph)의 공식 지원 대상이 아니며 서비스 이용약관 위반 소지가 있습니다.**
* 사용 여부 및 그로 인해 발생하는 계정 제재 등 모든 결과에 대한 책임은 전적으로 사용자 본인에게 있습니다.


## 사용법

```powershell
# 1. 오프라인 Dry-Run 검증 (에뮬레이터 입력 없음, 디버그 오버레이 PNG 생성)
python -m src.main auto-plan --stage 1-7 --max-per-stage 6 --no-sim
python -m src.main auto-run --dry-run --max-experiments 3 --debug-dir artifacts/autoplay_debug

# 2. 에뮬레이터(1280x720, ADB 활성화) 연결 점검 및 단일 인스턴스 실행
python -m src.main adb-check --connect 127.0.0.1:16384
python -m src.main auto-run --adb 127.0.0.1:16384 --max-experiments 5
```
