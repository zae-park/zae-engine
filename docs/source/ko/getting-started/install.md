# 설치 및 버전 선택

## 버전 선택

이 페이지는 @VERSION@ 버전을 설명합니다. 문서는 버전마다 따로 있습니다. 설치한 버전을 확인한 뒤 위쪽 메뉴에서 선택하세요.

```bash
python -c "from importlib.metadata import version; print(version('zae-engine'))"
```

다른 버전에도 같은 페이지가 있으면 그 페이지로 이동합니다. **안정**은 최신 릴리스이고, **개발**은 다음 버전으로 아직 바뀔 수 있습니다.

## 설치

[PyTorch 설치 안내](https://pytorch.org/get-started/locally/)에서 환경에 맞는 PyTorch를 선택한 후 zae-engine을 설치합니다.

````{only} dev
@VERSION@은 아직 릴리스되지 않았습니다. 아래 명령은 dev 브랜치의 현재 상태를 설치하며, 이 페이지보다 최신일 수 있습니다.

```bash
python -m pip install "zae-engine @ git+https://github.com/zae-park/zae-engine@dev"
```
````

````{only} stable
```bash
python -m pip install "zae-engine==@VERSION@"
```
````

설치를 확인합니다.

```bash
zae hello
```

@VERSION@ 버전은 Python 3.11.5 이상, 3.13 미만(3.11 또는 3.12)이 필요하며 PyTorch 2.13.0 CPU에서 검증했습니다. 가상 환경 사용을 권장합니다.

### 검증한 버전

| Python | PyTorch | 시스템 | 근거 |
| --- | --- | --- | --- |
| 3.11, 3.12 | 2.13.0 CPU | Linux, Windows | 변경할 때마다 전체 테스트 실행 |
| 3.12 | 2.16.0 | Linux, CPU로 실행 | 2026-12-26에 전체 테스트 한 번 실행 |
| 3.12 | 2.13.0, CUDA 13.0 | Windows, RTX 3070 한 장 | 정밀도, 체크포인트, 애드온 조합, GPU 한 장을 나눠 쓰는 프로세스 두 개 테스트 실행(최근 2026-12-27) |

허용 범위(Python >=3.11.5,<3.13, PyTorch >=2.13,<3)의 다른 버전도 설치할 수 있지만 검증하지는 않았습니다. 여러 GPU를 쓰는 학습은 Linux에서 GPU 두 장으로 검증했습니다. macOS는 검증하지 않았습니다. 기존 코드를 업그레이드하기 전에 [업그레이드](../guide/migration.md)를 읽어 주세요.

## 소스에서 설치

이 페이지는 커밋 `@REVISION@`에서 만들었습니다. 문서와 똑같은 코드를 실행하려면 이 커밋을 체크아웃해 설치합니다.

```bash
git clone https://github.com/zae-park/zae-engine
cd zae-engine
git checkout @REVISION@
python -m pip install .
python -m pip check
zae hello
```

재현 가능한 개발 환경은 [저장소 CPU 테스트 절차](https://github.com/zae-park/zae-engine/blob/@REVISION@/docs/handoff/CURRENT.md)와 `requirements-cpu-py311.txt`를 참고합니다.

## 선택 의존성

위 설치 명령의 패키지 이름 뒤에 `zae-engine[bert]`처럼 대괄호로 추가합니다. 소스에서 설치할 때는 `".[bert]"`로 씁니다.

- `bert`: Transformers를 설치합니다.
- `mlflow`: MLflow에 학습을 기록합니다.
- `web_log`: W&B에 학습을 기록합니다.
- `onnx`: 모델을 ONNX 파일로 내보냅니다.
- torchvision의 사전 학습 가중치를 사용하려면 호환되는 torchvision과 다운로드가 필요합니다.
- CUDA 및 분산 학습은 별도 검증 대상입니다. CPU 테스트 통과가 모든 GPU 조합의 동작을 보장하지 않습니다.

첫 번째 예제는 CPU와 로컬에서 생성한 데이터만 사용합니다.

## 보안 경계

- 신뢰할 수 있는 체크포인트만 불러옵니다. 새 StateManager 체크포인트는 확장자를 유지하되 제한된 텐서 및 상태 형식을 사용합니다. 기존 raw-pickle 옵티마이저/스케줄러 파일은 신뢰할 수 있는 로컬 파일에 한해서만 `load_state(allow_legacy_pickle=True)`로 명시적으로 마이그레이션합니다. 이 옵션은 문자열이나 정수가 아닌 Boolean 값만 받습니다. 다운로드했거나 신뢰할 수 없는 파일에는 이 옵션을 사용하지 않습니다. SchedulerChain은 하위 스케줄러 객체 대신 상태 딕셔너리를 저장합니다. 복원 전 동일한 체인과 옵티마이저를 구성해야 합니다. 객체를 포함한 torch 아카이브는 제한 로더에서 허용하지 않으며, 명시적 허용 옵션은 신뢰할 수 있는 기존 raw-pickle 파일에만 적용합니다.
- 이미지 URL 로딩은 HTTP(S) 응답과 크기, 픽셀 수, 지원되는 단일 프레임 형식을 검증합니다. Pillow ImageMath를 중단시킬 수 있는 INT32_MIN 픽셀이 포함된 32비트 정수 이미지도 거부합니다(CVE-2026-137940, 업스트림 미수정). 신뢰할 수 없는 이미지에 ImageMath 나눗셈이나 나머지 연산을 사용하지 마세요. SSRF 차단 필터나 신뢰할 수 없는 이미지의 샌드박스가 아닙니다.
- 사전 학습 BERT는 원격 코드를 비활성화하고 safetensors를 사용하며, UNet 가중치는 제한된 방식으로 불러옵니다.
- 미패치 취약점과 보안 검수 상태는 [보안 설계](https://github.com/zae-park/zae-engine/blob/dev/docs/design/security.md)를 참고합니다. 이전 공개 패키지에는 소급 적용되지 않습니다.
