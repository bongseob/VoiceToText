import whisperx
import datetime
import os
import torch
import argparse
import sys

# Windows에서 winget으로 설치된 ffmpeg 경로를 자동으로 찾아서 PATH에 추가
if sys.platform == "win32":
    import subprocess
    try:
        subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        # ffmpeg이 PATH에 없으면 winget 설치 경로 확인
        local_appdata = os.environ.get("LOCALAPPDATA", "")
        winget_path = os.path.join(local_appdata, "Microsoft", "WinGet", "Packages")
        if os.path.exists(winget_path):
            for root, dirs, files in os.walk(winget_path):
                if "ffmpeg.exe" in files:
                    ffmpeg_dir = root
                    os.environ["PATH"] += os.pathsep + ffmpeg_dir
                    print(f"FFmpeg found and added to PATH: {ffmpeg_dir}")
                    break

def format_timestamp(seconds: float):
    td = datetime.timedelta(seconds=seconds)
    total_seconds = int(td.total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    millis = int(td.microseconds / 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

def split_long_segments(segments, max_chars=16):
    """한글 기준 글자수가 너무 긴 세그먼트를 max_chars 단위로 분할합니다."""
    new_segments = []
    for seg in segments:
        text = seg['text'].strip()
        if len(text) <= max_chars:
            new_segments.append(seg)
            continue
            
        # 어절(공백) 단위로 분리하여 한글 특성에 맞게 재구성
        words = text.split()
        temp_segments = []
        current_chunk = ""
        
        for word in words:
            # 현재 덩어리에 단어를 추가했을 때 max_chars를 넘는지 확인
            test_chunk = (current_chunk + " " + word) if current_chunk else word
            if len(test_chunk) <= max_chars:
                current_chunk = test_chunk
            else:
                # 이미 넘었다면 현재까지의 덩어리를 저장하고 새로 시작
                if current_chunk:
                    temp_segments.append(current_chunk)
                
                # 단어 자체가 max_chars보다 긴 특별한 경우 (한글 특성상 드물지만 대비)
                if len(word) > max_chars:
                    # 단어를 글자 단위로 강제 분할
                    while len(word) > max_chars:
                        temp_segments.append(word[:max_chars])
                        word = word[max_chars:]
                    current_chunk = word
                else:
                    current_chunk = word
                    
        if current_chunk:
            temp_segments.append(current_chunk)
            
        # 시간 배분 (세그먼트 길이에 비례하여 균등 배분)
        seg_start = seg['start']
        seg_end = seg['end']
        duration = seg_end - seg_start
        num_splits = len(temp_segments)
        
        for i, sub_text in enumerate(temp_segments):
            new_segments.append({
                'text': sub_text,
                'start': seg_start + (i * duration / num_splits),
                'end': seg_start + ((i + 1) * duration / num_splits)
            })
            
    return new_segments

def write_srt(segments, output_file, max_chars=16):
    # 출력 전 길이 최적화
    processed_segments = split_long_segments(segments, max_chars=max_chars)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        idx = 1
        for segment in processed_segments:
            # WhisperX alignment 결과에 start/end 정보가 없는 경우가 있을 수 있음 (매칭 실패 등)
            if 'start' not in segment or 'end' not in segment:
                print(f"Warning: Skipping segment without timing info: {segment.get('text', '')}")
                continue
                
            start = format_timestamp(segment['start'])
            end = format_timestamp(segment['end'])
            text = segment['text'].strip()
            f.write(f"{idx}\n")
            f.write(f"{start} --> {end}\n")
            f.write(f"{text}\n\n")
            idx += 1

def transcribe(audio_path, output_path=None, device="cuda", batch_size=16, compute_type="float16", lyrics_text=None, language="ko", max_chars=16):
    print(f"Loading audio: {audio_path}")
    audio = whisperx.load_audio(audio_path)
    
    if lyrics_text is None:
        # 1. Transcribe with original whisper (batched)
        print(f"Loading Whisper model on {device} (Mode: Transcription)...")
        model = whisperx.load_model("large-v2", device, compute_type=compute_type)
        
        print(f"Transcribing {audio_path}...")
        result = model.transcribe(audio, batch_size=batch_size)
        language_code = result["language"]
        segments = result["segments"]
    else:
        # 1. Use provided lyrics text for alignment
        print(f"Mode: Alignment using provided lyrics...")
        language_code = language
        # 가사 텍스트를 줄 단위로 분절
        lines = [line.strip() for line in lyrics_text.split('\n') if line.strip()]
        
        # WhisperX.align은 초기 타임스탬프(start, end)가 있어야 작동함.
        # 오디오 길이를 기반으로 가사를 균등하게 배분하여 초기 가이드를 제공.
        audio_duration = len(audio) / 16000  # whisperx.load_audio는 16kHz 샘플링된 numpy array 반환
        line_duration = audio_duration / len(lines) if lines else 0
        
        segments = []
        for i, line in enumerate(lines):
            segments.append({
                "text": line,
                "start": i * line_duration,
                "end": (i + 1) * line_duration
            })
    
    # 2. Align whisper output (or provided lyrics)
    print(f"Loading Alignment model for language: {language_code}...")
    result_aligned = None
    try:
        model_a, metadata = whisperx.load_align_model(language_code=language_code, device=device)
        result_aligned = whisperx.align(segments, model_a, metadata, audio, device, return_char_alignments=False)
    except Exception as e:
        print(f"Alignment failed for '{language_code}': {e}. Trying fallback to 'en'...")
        try:
            model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
            result_aligned = whisperx.align(segments, model_a, metadata, audio, device, return_char_alignments=False)
        except Exception as fallback_e:
            print(f"Fallback alignment also failed: {fallback_e}")
            # 정렬에 완전히 실패한 경우, 초기 배분된 segments라도 사용하여 SRT 생성 시도
            result_aligned = {"segments": segments}
    
    # 3. Output as SRT
    if result_aligned:
        if output_path is None:
            output_path = os.path.splitext(audio_path)[0] + ".srt"
        
        print(f"Writing output to {output_path}...")
        write_srt(result_aligned["segments"], output_path, max_chars=max_chars)
    else:
        print("Error: No alignment results to write.")
    
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WhisperX MP3 to SRT Transcriber / Aligner")
    parser.add_argument("audio", help="Path to the audio file (mp3, wav, etc.)")
    parser.add_argument("--lyrics", help="Path to the lyrics text file (.txt)")
    parser.add_argument("--lang", default="ko", help="Language code (default: ko)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use (cuda or cpu)")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for transcription")
    parser.add_argument("--compute_type", default="float16" if torch.cuda.is_available() else "int8", help="Compute type")
    parser.add_argument("--max_chars", type=int, default=16, help="Maximum characters per line")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio):
        print(f"Error: File {args.audio} not found.")
    else:
        lyrics_content = None
        if args.lyrics and os.path.exists(args.lyrics):
            with open(args.lyrics, 'r', encoding='utf-8') as f:
                lyrics_content = f.read()
                
        transcribe(
            args.audio, 
            device=args.device, 
            batch_size=args.batch_size, 
            compute_type=args.compute_type, 
            lyrics_text=lyrics_content,
            language=args.lang,
            max_chars=args.max_chars
        )
