# 개발 및 기여

이 문서는 커밋 `@REVISION@`에서 만든 @VERSION@ 버전을 설명합니다.

- [로드맵과 단계별 검증 기준](https://github.com/zae-park/zae-engine/blob/dev/TODO.md)
- [현재 구현 및 검증 사항](https://github.com/zae-park/zae-engine/blob/dev/docs/handoff/CURRENT.md)
- [기여 방법 및 검수 규칙](https://github.com/zae-park/zae-engine/blob/dev/AGENTS.md)
- [릴리스와 변경 사항](https://github.com/zae-park/zae-engine/releases)

구현마다 공개 import, 호환성, 설치된 wheel 테스트를 검토합니다. CUDA, 전체 사전 학습 가중치, 온라인 로거, 내보낸 모델의 런타임 일치 여부는 별도로 검증해야 합니다.

[문서 기여 가이드](https://github.com/zae-park/zae-engine/blob/dev/docs/README.md)에서 문서 빌드 방법을 확인하세요. 직접 작성한 한국어 및 영어 페이지는 경로 단위로 대응하며, 자동 생성된 Python Docstring은 원문 언어를 유지합니다.

## 문서 버전

패키지 버전마다 문서가 따로 있습니다. 모든 페이지의 위쪽 메뉴에서 선택할 수 있습니다.

- [안정](https://zae-park.github.io/zae-engine/): main에서 만든 최신 릴리스 문서입니다.
- [개발](https://zae-park.github.io/zae-engine/dev/): dev 브랜치에서 만든 다음 버전 문서로, 아직 바뀔 수 있습니다.
- [전체 버전](https://zae-park.github.io/zae-engine/versions/): 같은 버전의 이전 배포본도 소스 커밋과 함께 볼 수 있습니다.

각 페이지는 해당 버전의 동작만 설명합니다. 이전 버전과의 차이는 "버전에 추가"나 "버전에서 변경" 같은 표시로 알리고, [업그레이드](../guide/migration.md)에 모아 둡니다.

각 배포본의 build-info.json에는 버전과 소스 커밋이 있습니다. main 문서는 PyPI 패키지보다 몇 분 먼저 공개될 수 있습니다.
