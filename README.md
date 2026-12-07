### 1. 모델 다운로드

[AudioLDM 모델 다운로드](https://drive.google.com/drive/folders/161FHNTlwCEarK4MLDcW78kfUov-sPvnJ?usp=sharing)

위 링크에서 다음 두 모델을 다운로드합니다.

- audioldm-s-full-v2.ckpt
- ver5_audioldm_dpo.ckpt

다운로드한 파일명은 바꾸지 않고 프로젝트의 `checkpoints` 폴더에 저장합니다.

```text
AudioLDM-DPO/
└── checkpoints/
    ├── audioldm-s-full-v2.ckpt
    └── ver5_audioldm_dpo.ckpt
```

### 2. 실행 환경 설치

Python 3.10과 NVIDIA GPU 1장이 필요합니다. CUDA가 동작하는 PyTorch를 사용합니다.

```bash
git clone https://github.com/ailiker/AudioLDM-DPO.git
cd AudioLDM-DPO
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows에서는 가상환경 활성화 명령만 바꿉니다.

```bash
.venv\Scripts\activate
```

### 3. 실행 방법

프로젝트 폴더에서 다음 명령을 실행합니다.

```bash
python app.py
```

브라우저에서 http://127.0.0.1:7860 을 엽니다.

Text Prompt에 문장을 입력합니다. Seed, 오디오 길이, 샘플링 스텝, Guidance Scale은 두 모델에 같은 값이 적용됩니다. `오디오 생성`을 누르면 Base AudioLDM과 DPO ver5 결과가 각각 재생됩니다.

각 오디오 플레이어의 다운로드 버튼이나 아래의 WAV 다운로드 항목에서 생성된 두 WAV 파일을 저장합니다.

테스트에 사용한 프롬프트는 다음 11개입니다.

1. Boots crunching on fresh snow
2. A sheep bleating while strong wind is blowing
3. A bus engine running while a cat is meowing
4. A vacuum cleaner running while rain is falling outside
5. A cow mooing while thunder is rumbling.
6. A cat purring while a dog is panting.
7. A residential courtyard with a broom sweeping, a garden hose spraying, and a cat purring.
8. A taxi stand with idling engines, luggage being loaded, and taxi doors closing.
9. A dog growling quietly.
10. A wolf howling while a waterfall is rushing.
11. A car door slamming shut.
