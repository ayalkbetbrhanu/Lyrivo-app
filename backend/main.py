
import json
import os
import re
import secrets

from pathlib import Path
from uuid import uuid4

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Header,
    Depends
)
from pydantic import BaseModel, Field


# API Authentication

API_KEY = os.environ.get("LYRIVO_API_KEY")

if not API_KEY:
    raise RuntimeError("LYRIVO_API_KEY is not configured")


async def verify_api_key(
    x_api_key: str = Header(...)
):
    if not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid API Key"
        )

    return True


# FastAPI Application

app = FastAPI(
    title="AI Lyrics Video Generator",
    description="AI-powered Lyrics Video Generator API",
    version="1.0.0"
)


# Directories

BASE_DIR = Path(__file__).parent

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

LYRICS_DIR = BASE_DIR / "lyrics"
LYRICS_DIR.mkdir(exist_ok=True)

FRONTEND_DIR = BASE_DIR.parent / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

MAX_SIZE = 50 * 1024 * 1024


# Request Models

class LyricsRequest(BaseModel):
    lyrics: str = Field(min_length=1, max_length=20000)


class LineTiming(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class TimingRequest(BaseModel):
    timings: list[LineTiming] = Field(
        min_length=1,
        max_length=1000
    )


class WordTiming(BaseModel):
    line: int = Field(ge=1)
    word_index: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=200)
    romanized: str = Field(min_length=1, max_length=300)
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class WordTimingRequest(BaseModel):
    word_timings: list[WordTiming] = Field(
        min_length=1,
        max_length=5000
    )


# Public Endpoints

@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/studio")
def studio():
    return FileResponse(FRONTEND_DIR / "studio.html")


@app.get("/health")
def health():
    return {"status": "healthy"}


# Upload Song

@app.post(
    "/upload",
    dependencies=[Depends(verify_api_key)]
)
async def upload_song(file: UploadFile = File(...)):

    allowed_extensions = {".mp3", ".wav"}

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is missing"
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only MP3 and WAV files are allowed"
        )

    saved_name = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / saved_name
    total_size = 0

    try:
        with file_path.open("wb") as output:

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File is larger than 50 MB"
                    )

                output.write(chunk)

    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    finally:
        await file.close()

    return {
        "status": "success",
        "message": "Song uploaded successfully!",
        "original_filename": file.filename,
        "saved_filename": saved_name,
        "size_bytes": total_size
    }



# Download Uploaded Audio

@app.get(
    "/audio/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def download_audio(saved_filename: str):

    if not re.fullmatch(
        r"[0-9a-f]{32}\.(mp3|wav)",
        saved_filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    song_path = UPLOAD_DIR / saved_filename

    if not song_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Song not found"
        )

    return FileResponse(
        path=song_path,
        media_type="audio/mpeg" if song_path.suffix == ".mp3" else "audio/wav",
        filename=saved_filename
    )


# Save Lyrics

@app.post(
    "/lyrics/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def save_lyrics(
    saved_filename: str,
    data: LyricsRequest
):

    if not re.fullmatch(
        r"[0-9a-f]{32}\.(mp3|wav)",
        saved_filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    song_path = UPLOAD_DIR / saved_filename

    if not song_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Song file not found"
        )

    lyrics_text = data.lyrics.strip()

    if not lyrics_text:
        raise HTTPException(
            status_code=400,
            detail="Lyrics cannot be empty"
        )

    lyrics_path = LYRICS_DIR / f"{song_path.stem}.json"

    lyrics_data = {
        "song_filename": saved_filename,
        "lyrics": lyrics_text
    }

    with lyrics_path.open("w", encoding="utf-8") as output:
        json.dump(
            lyrics_data,
            output,
            ensure_ascii=False,
            indent=4
        )

    return {
        "status": "success",
        "message": "Lyrics saved successfully!",
        "lines": len([
            line for line in lyrics_text.splitlines()
            if line.strip()
        ])
    }


# Save Line Timings

@app.post(
    "/timing/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def save_timing(
    saved_filename: str,
    data: TimingRequest
):

    if not re.fullmatch(
        r"[0-9a-f]{32}\.(mp3|wav)",
        saved_filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    song_path = UPLOAD_DIR / saved_filename
    lyrics_path = LYRICS_DIR / f"{song_path.stem}.json"

    if not song_path.exists() or not lyrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Song or lyrics not found"
        )

    with lyrics_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    lyric_lines = [
        line.strip()
        for line in saved_data["lyrics"].splitlines()
        if line.strip()
    ]

    if len(data.timings) != len(lyric_lines):
        raise HTTPException(
            status_code=400,
            detail=f"Expected {len(lyric_lines)} timing entries"
        )

    for index, timing in enumerate(data.timings):

        if timing.end <= timing.start:
            raise HTTPException(
                status_code=400,
                detail=f"End time must be greater than start time at line {index + 1}"
            )

        if timing.text.strip() != lyric_lines[index]:
            raise HTTPException(
                status_code=400,
                detail=f"Text does not match lyric line {index + 1}"
            )

    saved_data["timings"] = [
        timing.model_dump()
        for timing in data.timings
    ]

    with lyrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            saved_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    return {
        "status": "success",
        "message": "Lyrics timing saved successfully!",
        "timed_lines": len(data.timings)
    }


# Get Lyrics

@app.get(
    "/lyrics/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def get_lyrics(saved_filename: str):

    if not re.fullmatch(
        r"[0-9a-f]{32}\.(mp3|wav)",
        saved_filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    song_path = UPLOAD_DIR / saved_filename
    lyrics_path = LYRICS_DIR / f"{song_path.stem}.json"

    if not song_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Song not found"
        )

    if not lyrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Lyrics not found"
        )

    with lyrics_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# Save Word-Level Timings

@app.post(
    "/word-timing/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def save_word_timing(
    saved_filename: str,
    data: WordTimingRequest
):

    if not re.fullmatch(
        r"[0-9a-f]{32}\.(mp3|wav)",
        saved_filename
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid filename"
        )

    song_path = UPLOAD_DIR / saved_filename
    lyrics_path = LYRICS_DIR / f"{song_path.stem}.json"

    if not song_path.exists() or not lyrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Song or lyrics not found"
        )

    for index, word in enumerate(data.word_timings):

        if word.end <= word.start:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid timing at word {index + 1}"
            )

    with lyrics_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    saved_data["word_timings"] = [
        word.model_dump()
        for word in data.word_timings
    ]

    with lyrics_path.open("w", encoding="utf-8") as file:
        json.dump(
            saved_data,
            file,
            ensure_ascii=False,
            indent=4
        )

    return {
        "status": "success",
        "message": "Word timings saved successfully!",
        "total_words": len(data.word_timings)
    }



# ===== LYRIVO AUTOMATIC MMS_FA WORD TIMING =====
@app.post(
    "/generate-timings/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def generate_word_timings(saved_filename: str):
    import requests

    if not re.fullmatch(r"[0-9a-f]{32}\.(mp3|wav)", saved_filename):
        raise HTTPException(status_code=400, detail="Invalid filename")

    song_path = UPLOAD_DIR / saved_filename
    lyrics_path = LYRICS_DIR / f"{song_path.stem}.json"

    if not song_path.exists() or not lyrics_path.exists():
        raise HTTPException(status_code=404, detail="Song or lyrics not found")

    mms_fa_url = os.environ.get("LYRIVO_MMS_FA_URL", "").rstrip("/")
    if not mms_fa_url:
        raise HTTPException(
            status_code=503,
            detail="MMS_FA API URL is not configured"
        )

    with lyrics_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    lyrics_text = saved_data.get("lyrics", "").strip()
    if not lyrics_text:
        raise HTTPException(status_code=400, detail="Lyrics are empty")

    if song_path.stat().st_size > MAX_SIZE:
        raise HTTPException(status_code=413, detail="Audio file is too large")

    audio_type = "audio/mpeg" if saved_filename.endswith(".mp3") else "audio/wav"

    try:
        with song_path.open("rb") as audio_file:
            response = requests.post(
                f"{mms_fa_url}/align",
                headers={"X-API-Key": API_KEY},
                data={"lyrics": lyrics_text},
                files={
                    "audio": (saved_filename, audio_file, audio_type)
                },
                timeout=300
            )
        response.raise_for_status()
        result = response.json()

    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="MMS_FA processing timed out")
    except requests.exceptions.HTTPError:
        raise HTTPException(
            status_code=502,
            detail=f"MMS_FA API error: {response.status_code} - {response.text[:500]}"
        )
    except requests.exceptions.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Could not connect to MMS_FA API: {str(error)}"
        )
    except ValueError:
        raise HTTPException(status_code=502, detail="Invalid response from MMS_FA API")

    if result.get("status") != "success":
        raise HTTPException(status_code=502, detail="MMS_FA alignment failed")

    try:
        validated = WordTimingRequest.model_validate({
            "word_timings": result.get("word_timings", [])
        })
    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Invalid word timing data: {str(error)}"
        )

    expected_words = [
        word
        for line in lyrics_text.splitlines()
        if line.strip()
        for word in line.split()
    ]
    received_words = [word.text for word in validated.word_timings]

    if received_words != expected_words:
        raise HTTPException(
            status_code=502,
            detail="MMS_FA returned words that do not match the saved lyrics"
        )

    saved_data["word_timings"] = [
        word.model_dump() for word in validated.word_timings
    ]

    with lyrics_path.open("w", encoding="utf-8") as file:
        json.dump(saved_data, file, ensure_ascii=False, indent=4)

    return {
        "status": "success",
        "message": "Word timings generated and saved successfully!",
        "total_words": len(validated.word_timings),
        "total_lines": len([
            line for line in lyrics_text.splitlines() if line.strip()
        ])
    }


# ===== LYRIVO LOCAL ONNX WORD TIMING =====
@app.post(
    "/generate-timings-local/{saved_filename}",
    dependencies=[Depends(verify_api_key)]
)
def generate_word_timings_local(saved_filename: str):
    from onnx_aligner import align_lyrics

    if not re.fullmatch(r"[0-9a-f]{32}\.(mp3|wav)", saved_filename):
        raise HTTPException(status_code=400, detail="Invalid filename")

    song_path = UPLOAD_DIR / saved_filename
    lyrics_path = LYRICS_DIR / f"{song_path.stem}.json"

    if not song_path.exists() or not lyrics_path.exists():
        raise HTTPException(status_code=404, detail="Song or lyrics not found")

    if song_path.stat().st_size > MAX_SIZE:
        raise HTTPException(status_code=413, detail="Audio file is too large")

    with lyrics_path.open("r", encoding="utf-8") as file:
        saved_data = json.load(file)

    lyrics_text = str(saved_data.get("lyrics") or "").strip()
    if not lyrics_text:
        raise HTTPException(status_code=400, detail="Lyrics are empty")

    try:
        word_timings = align_lyrics(song_path, lyrics_text)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Local ONNX model not found")
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error))
    except RuntimeError:
        raise HTTPException(status_code=500, detail="Local ONNX alignment failed")
    except Exception:
        raise HTTPException(status_code=500, detail="Unexpected local alignment error")

    try:
        validated = WordTimingRequest.model_validate({
            "word_timings": word_timings
        })
    except Exception:
        raise HTTPException(status_code=500, detail="Invalid local timing data")

    expected_words = [
        word
        for line in lyrics_text.splitlines()
        if line.strip()
        for word in line.split()
    ]
    received_words = [word.text for word in validated.word_timings]

    if received_words != expected_words:
        raise HTTPException(
            status_code=500,
            detail="Local aligner returned words that do not match the saved lyrics"
        )

    saved_data["word_timings"] = [
        word.model_dump() for word in validated.word_timings
    ]

    with lyrics_path.open("w", encoding="utf-8") as file:
        json.dump(saved_data, file, ensure_ascii=False, indent=4)

    return {
        "status": "success",
        "message": "Local ONNX word timings generated and saved successfully!",
        "total_words": len(validated.word_timings),
        "total_lines": len([
            line for line in lyrics_text.splitlines() if line.strip()
        ])
    }
