# 🎵 VoiceToText: WhisperX 기반 가사 추출기

WhisperX를 활용하여 MP3 오디오 파일에서 고정밀 음성 인식을 수행하고, `.srt` 자막 파일을 생성하는 도구입니다. Streamlit 기반의 웹 GUI를 통해 누구나 쉽게 사용할 수 있습니다.

## 🚀 주요 기능

- **고정밀 AI 전사**: OpenAI의 Whisper 모델을 개선한 WhisperX를 사용하여 매우 정확한 음성 인식을 지원합니다.
- **가사 동기화(Alignment)**: 이미 텍스트 가사를 가지고 있는 경우, 오디오와 대조하여 완벽한 타이밍 정보를 생성합니다.
- **한글 최적화 자막**: 가독성을 위해 한 줄당 12~16자(한글 기준)가 되도록 자동으로 자막을 분할합니다.
- **직관적인 Web UI**: Streamlit을 사용하여 파일 업로드, 텍스트 복사/붙여넣기, 자막 미리보기 및 다운로드 기능을 제공합니다.
- **자동 환경 설정**: Windows 환경에서 `ffmpeg`를 자동으로 탐지하고 GPU 가속을 지원합니다.

## 🛠️ 설치 및 실행 방법

### 1. 요구 사항
- Python 3.10 이상
- `uv` (빠른 패키지 관리자) 권장
- [FFmpeg](https://ffmpeg.org/) (시스템 설치 필요)

### 2. 가상환경 구축 및 라이브러리 설치
```powershell
# 가상환경 생성 및 실행
uv venv .venv
.\.venv\Scripts\activate

# 필수 라이브러리 설치
uv pip install git+https://github.com/m-bain/whisperX.git
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
uv pip install streamlit koreanize-matplotlib
```

### 3. 프로그램 실행
```powershell
streamlit run app_st.py
```

## 📁 폴더 구조
- `input/`: 업로드된 원본 오디오 파일 보관
- `output/`: 생성된 `.srt` 자막 파일 저장
- `transcribe.py`: WhisperX 엔진 및 처리 로직
- `app_st.py`: Streamlit 웹 인터페이스

## ⚠️ 주의 사항
- 모델(`large-v2`)을 처음 실행할 때 약 3GB의 모델 파일 다운로드가 진행됩니다.
- GPU(NVIDIA)가 있는 환경에서 훨씬 빠른 속도로 작동합니다.

## 📝 라이선스
MIT License
