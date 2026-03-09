import gradio as gr
import os
import transcribe
import torch

# 폴더 설정
INPUT_DIR = "input"
OUTPUT_DIR = "output"

os.makedirs(INPUT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_audio(audio_path, batch_size, compute_type):
    if audio_path is None:
        return "파일을 업로드해주세요."
    
    file_name = os.path.basename(audio_path)
    output_srt = os.path.join(OUTPUT_DIR, os.path.splitext(file_name)[0] + ".srt")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        transcribe.transcribe(
            audio_path, 
            output_path=output_srt, 
            device=device, 
            batch_size=int(batch_size), 
            compute_type=compute_type
        )
        return output_srt
    except Exception as e:
        return f"오류 발생: {str(e)}"

# Gradio 인터페이스 구성
with gr.Blocks(title="WhisperX 가사 추출기") as demo:
    gr.Markdown("# 🎵 WhisperX 가사 추출 및 SRT 생성기")
    gr.Markdown("MP3 파일을 업로드하면 고정밀 음성 인식을 통해 .srt 자막 파일을 생성합니다.")
    
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(label="MP3 파일 업로드", type="filepath")
            batch_size = gr.Slider(minimum=1, maximum=32, value=16, step=1, label="배치 크기 (Batch Size)")
            compute_type = gr.Dropdown(
                choices=["float16", "int8", "float32"], 
                value="float16" if torch.cuda.is_available() else "int8", 
                label="연산 타입 (Compute Type)"
            )
            submit_btn = gr.Button("가사 추출 시작", variant="primary")
        
        with gr.Column():
            output_file = gr.File(label="생성된 SRT 파일 다운로드")
    
    submit_btn.click(
        fn=process_audio,
        inputs=[audio_input, batch_size, compute_type],
        outputs=output_file
    )

if __name__ == "__main__":
    demo.launch()
