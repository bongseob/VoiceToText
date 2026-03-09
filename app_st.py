import streamlit as st
import os
import torch
import transcribe
from datetime import datetime

# 페이지 설정
st.set_page_config(page_title="WhisperX 가사 추출기", page_icon="🎵")

# 폴더 설정
INPUT_DIR = "input"
OUTPUT_DIR = "output"
os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

st.title("🎵 WhisperX 가사 추출 및 SRT 생성기")
st.markdown("""
음악 파일(MP3 등)과 선택적으로 가사 파일(.txt)을 업로드하여 자막을 생성합니다.
가사 파일을 업로드하면 훨씬 더 정확한 타이밍의 `.srt` 파일을 얻을 수 있습니다.
""")

with st.sidebar:
    st.header("⚙️ 설정")
    batch_size = st.slider("배치 크기 (Batch Size)", min_value=1, max_value=32, value=16)
    compute_type = st.selectbox(
        "연산 타입 (Compute Type)",
        options=["float16", "int8", "float32"],
        index=0 if torch.cuda.is_available() else 1
    )
    lang = st.text_input("언어 코드 (예: ko, en, ja)", value="ko")
    max_chars = st.slider("한 줄 최대 글자 수 (한글 기준)", min_value=5, max_value=50, value=16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    st.info(f"현재 사용 기기: **{device.upper()}**")

# 오디오 파일 업로드
uploaded_audio = st.file_uploader("MP3 파일을 선택하세요", type=["mp3", "wav", "m4a"])

# 가사 입력 방식 선택
st.subheader("📝 가사 입력 (선택 사항)")
input_method = st.radio("가사 입력 방식", ["파일 업로드", "텍스트 직접 입력"], horizontal=True)

lyrics_text = None
if input_method == "파일 업로드":
    uploaded_lyrics = st.file_uploader("원본 가사 텍스트 파일을 선택하세요", type=["txt"])
    if uploaded_lyrics is not None:
        lyrics_text = uploaded_lyrics.read().decode("utf-8")
else:
    lyrics_text = st.text_area("여기에 가사를 복사해서 붙여넣으세요", height=200)

if uploaded_audio is not None:
    # 오디오 파일 저장
    audio_path = os.path.join(INPUT_DIR, uploaded_audio.name)
    with open(audio_path, "wb") as f:
        f.write(uploaded_audio.getbuffer())
    
    st.audio(audio_path)
    
    if lyrics_text:
        st.success("✅ 가사가 준비되었습니다. 정렬 모드로 진행합니다.")
        with st.expander("가사 내용 확인"):
            st.text(lyrics_text)
    
    if st.button("가사 추출/정렬 시작", type="primary"):
        output_srt_name = os.path.splitext(uploaded_audio.name)[0] + ".srt"
        output_path = os.path.join(OUTPUT_DIR, output_srt_name)
        
        status_text = "전사 및 정렬 중..." if lyrics_text is None else "기존 가사 정렬 중..."
        with st.spinner(f"WhisperX가 {status_text} 잠시만 기다려주세요..."):
            try:
                transcribe.transcribe(
                    audio_path,
                    output_path=output_path,
                    device=device,
                    batch_size=batch_size,
                    compute_type=compute_type,
                    lyrics_text=lyrics_text,
                    language=lang,
                    max_chars=max_chars
                )
                
                st.success("✅ 처리 완료!")
                
                # 결과 읽기 및 다운로드 버튼
                with open(output_path, "r", encoding="utf-8") as f:
                    srt_content = f.read()
                
                st.download_button(
                    label="📥 SRT 파일 다운로드",
                    data=srt_content,
                    file_name=output_srt_name,
                    mime="text/plain"
                )
                
                st.text_area("미리보기", srt_content, height=300)
                
            except Exception as e:
                st.error(f"❌ 오류가 발생했습니다: {str(e)}")
