# 설치 및 버전 선택

## 공개 패키지

[PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 환경에 맞는 PyTorch를 선택한 후 zae-engine을 설치합니다.

```bash
python -m pip install zae-engine
zae hello
```

보안 업데이트가 반영된 개발 소스는 Python 3.11.5 이상, 3.13 미만(3.11 또는 3.12)을 요구하며 PyTorch 2.13.0 CPU를 검증 기준으로 삼습니다. 승인된 개발 버전의 지원 범위 변경이며 기존 공개 패키지에는 적용되지 않습니다. 가상 환경 사용을 권장합니다. PyPI의 최신 패키지가 이 문서와 동일한 소스 버전이라는 보장은 없습니다.

### 검증한 버전

| Python | PyTorch | 시스템 | 근거 |
| --- | --- | --- | --- |
| 3.11, 3.12 | 2.13.0 CPU | Linux, Windows | 변경할 때마다 전체 테스트 실행 |
| 3.12 | 2.16.0 | Linux, CPU로 실행 | 2026-12-26에 전체 테스트 한 번 실행 |
| 3.12 | 2.13.0, CUDA 13.0 | Windows, RTX 3070 한 장 | 정밀도, 체크포인트, 애드온 조합, GPU 한 장을 나눠 쓰는 프로세스 두 개 테스트 실행(최근 2026-12-27) |

허용 범위(Python >=3.11.5,<3.13, PyTorch >=2.13,<3)의 다른 버전도 설치할 수 있지만 검증하지는 않았습니다. 여러 GPU를 쓰는 학습과 macOS도 검증하지 않았습니다. 기존 코드를 업그레이드하기 전에 [0.7.6에서 이전하기](../guide/migration.md)를 읽어 주세요.

## 소스에서 설치

문서와 일치하는 예제를 실행하려면 해당 소스 커밋 또는 릴리스 태그를 체크아웃한 후 설치합니다.

```bash
python -m pip install .
python -m pip check
zae hello
```

재현 가능한 개발 환경은 [저장소 CPU 테스트 절차](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)와 `requirements-cpu-py311.txt`를 참고합니다.

## 선택 의존성

- `pip install "zae-engine[bert]"`: Transformers 선택 의존성을 설치합니다.
- `pip install "zae-engine[web_log]"`: 현재 소스 패키지의 웹 로거 선택 의존성을 설치합니다.
- torchvision의 사전 학습 가중치를 사용하려면 호환되는 torchvision과 다운로드가 필요합니다.
- CUDA 및 분산 학습은 별도 검증 대상입니다. CPU 테스트 통과가 모든 GPU 조합의 동작을 보장하지 않습니다.

첫 번째 예제는 CPU와 로컬에서 생성한 데이터만 사용합니다.

## 보안 경계

- 신뢰할 수 있는 체크포인트만 불러옵니다. 새 StateManager 체크포인트는 확장자를 유지하되 제한된 텐서 및 상태 형식을 사용합니다. 기존 raw-pickle 옵티마이저/스케줄러 파일은 신뢰할 수 있는 로컬 파일에 한해서만 `load_state(allow_legacy_pickle=True)`로 명시적으로 마이그레이션합니다. 이 옵션은 문자열이나 정수가 아닌 Boolean 값만 받습니다. 다운로드했거나 신뢰할 수 없는 파일에는 이 옵션을 사용하지 않습니다. SchedulerChain은 하위 스케줄러 객체 대신 상태 딕셔너리를 저장합니다. 복원 전 동일한 체인과 옵티마이저를 구성해야 합니다. 객체를 포함한 torch 아카이브는 제한 로더에서 허용하지 않으며, 명시적 허용 옵션은 신뢰할 수 있는 기존 raw-pickle 파일에만 적용합니다.
- 이미지 URL 로딩은 HTTP(S) 응답과 크기, 픽셀 수, 지원되는 단일 프레임 형식을 검증합니다. Pillow ImageMath를 중단시킬 수 있는 INT32_MIN 픽셀이 포함된 32비트 정수 이미지도 거부합니다(CVE-2026-137940, 업스트림 미수정). 신뢰할 수 없는 이미지에 ImageMath 나눗셈이나 나머지 연산을 사용하지 마세요. SSRF 차단 필터나 신뢰할 수 없는 이미지의 샌드박스가 아닙니다.
- 사전 학습 BERT는 원격 코드를 비활성화하고 safetensors를 사용하며, UNet 가중치는 제한된 방식으로 불러옵니다.
- 미패치 취약점과 보안 검수 상태는 [보안 설계](https://github.com/zae-park/zae-engine/blob/dev/docs/design/security.md)를 참고합니다. 이전 공개 패키지에는 소급 적용되지 않습니다.
