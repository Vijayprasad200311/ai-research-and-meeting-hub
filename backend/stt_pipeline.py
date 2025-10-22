# backend/stt_pipeline.py
import os
import whisper
import traceback

# Optionally add ffmpeg bin to PATH if you need a local ffmpeg binary (Windows example)
# Ensure this path exists on your machine or comment it out.
_ffmpeg_path = r"C:\\Users\\vijay\\Downloads\\ffmpeg-8.0-full_build\ffmpeg-8.0-full_build\bin"
if os.path.exists(_ffmpeg_path):
    os.environ["PATH"] = _ffmpeg_path + os.pathsep + os.environ.get("PATH", "")


def transcribe_audio(audio_path: str, output_txt: str = "data/meeting.txt") -> str:
    """
    Transcribe audio to text using Whisper (local).

    Behavior:
    - Read desired Whisper model from env var WHISPER_MODEL (e.g. 'small', 'base', 'tiny').
    - Try the requested model; on failure try progressively smaller models ('small' -> 'base' -> 'tiny').
    - Catch OSError WinError 1455 (paging file too small) and print actionable remediation steps.

    Returns transcript as string and writes to output_txt.
    """
    print(f"🎤 Transcribing {audio_path} ...")

    # Preferred model from env var or default to 'small'
    preferred = os.getenv("WHISPER_MODEL", "small")
    candidates = [preferred]
    # Ensure we try progressively smaller models if the preferred one fails
    for m in ("small", "base", "tiny"):
        if m not in candidates:
            candidates.append(m)

    last_exc = None
    for model_name in candidates:
        try:
            print(f"ℹ️ Loading Whisper model: {model_name}")
            model = whisper.load_model(model_name)
            result = model.transcribe(audio_path, fp16=False)
            transcript = result.get("text", "").strip()

            os.makedirs(os.path.dirname(output_txt) or ".", exist_ok=True)
            with open(output_txt, "w", encoding="utf-8") as f:
                f.write(transcript)

            print(f"✅ Transcription saved to {output_txt} (model={model_name})")
            return transcript

        except OSError as ose:
            last_exc = ose
            # Windows paging file error (WinError 1455) is raised as OSError
            if getattr(ose, "winerror", None) == 1455 or "paging file" in str(ose).lower():
                print("⚠️ System error while running transcription: The paging file (virtual memory) is too small.")
                print("This happens when large processes (ffmpeg/whisper) need more virtual memory than available.")
                print("Remedies:")
                print("  - Increase Windows virtual memory (pagefile) size in System > Advanced > Performance > Virtual memory.")
                print("  - Use a smaller Whisper model: set environment variable WHISPER_MODEL=tiny and re-run.")
                print("  - Ensure you have enough free disk space for the pagefile.")
                print("  - Run this script on a machine with more RAM.")
                print("Full exception:\n", traceback.format_exc())
                raise
            else:
                print(f"⚠️ OSError while using whisper model {model_name}: {ose}")
                last_exc = ose
                continue

        except Exception as e:
            last_exc = e
            print(f"⚠️ Failed with Whisper model {model_name}: {e}")
            # try next smaller model
            continue

    # If we got here, all models failed
    print("❌ All Whisper models failed to transcribe the audio. Last error:\n", repr(last_exc))
    raise last_exc
