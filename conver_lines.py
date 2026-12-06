import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import cache
from pathlib import Path

audioExtensions = {".opus", ".ogg", ".wav", ".mp3", ".flac", ".m4a"}
creditsPerMinute = 1000
dollarsPerMinute = 0.12
outputExtensionByCodec = {"mp3": ".mp3", "pcm": ".wav", "wav": ".wav", "opus": ".opus"}
takeLogColumns = ["wave", "take", "seed", "voiceSettings", "file", "error", "seconds"]
decodeLocksByFolder = {}
decodeLocksGuard = threading.Lock()


class OutOfCreditsOrUnauthorized(Exception):
    pass


def requireTool(toolName):
    if not shutil.which(toolName):
        sys.exit(f"{toolName} was not found on PATH; install ffmpeg (winget install Gyan.FFmpeg) and reopen PowerShell")


def readOpusDurationSeconds(clipPath):
    with clipPath.open("rb") as clipFile:
        headerBytes = clipFile.read(512)
        clipFile.seek(0, 2)
        clipFile.seek(max(0, clipFile.tell() - 65536))
        tailBytes = clipFile.read()
    opusHeaderIndex = headerBytes.find(b"OpusHead")
    lastPageIndex = tailBytes.rfind(b"OggS")
    if opusHeaderIndex < 0 or lastPageIndex < 0 or lastPageIndex + 14 > len(tailBytes):
        return None
    granulePosition = int.from_bytes(tailBytes[lastPageIndex + 6:lastPageIndex + 14], "little")
    if granulePosition >= 1 << 63:
        return None
    preSkipSamples = int.from_bytes(headerBytes[opusHeaderIndex + 10:opusHeaderIndex + 12], "little")
    return max(0, granulePosition - preSkipSamples) / 48000


@cache
def measureDurationSeconds(clipPath):
    if clipPath.suffix.lower() in (".opus", ".ogg"):
        opusSeconds = readOpusDurationSeconds(clipPath)
        if opusSeconds is not None:
            return opusSeconds
    probeResult = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                  "-of", "default=nw=1:nk=1", str(clipPath)], capture_output=True, text=True)
    try:
        return float(probeResult.stdout.strip())
    except ValueError:
        return 0.0


def decodeToWav(sourcePath, destinationPath):
    destinationPath.parent.mkdir(parents=True, exist_ok=True)
    partialPath = destinationPath.with_suffix(".part.wav")
    ffmpegResult = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(sourcePath), "-ac", "1", "-ar", "44100",
                                   "-c:a", "pcm_s16le", str(partialPath)], capture_output=True, text=True)
    if ffmpegResult.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {sourcePath.name}: {ffmpegResult.stderr.strip()[:300]}")
    partialPath.replace(destinationPath)


def ensureOriginalWav(clipPath, waveFolder):
    with decodeLocksGuard:
        waveFolderLock = decodeLocksByFolder.setdefault(waveFolder, threading.Lock())
    with waveFolderLock:
        originalWavPath = waveFolder / "original.wav"
        if not originalWavPath.exists():
            decodeToWav(clipPath, originalWavPath)
        return originalWavPath


def findExistingTake(waveFolder, takeStem):
    if not waveFolder.exists():
        return None
    for candidatePath in waveFolder.glob(takeStem + ".*"):
        if candidatePath.suffix.lower() in audioExtensions and ".part" not in candidatePath.name:
            return candidatePath
    return None


def selectClips(arguments):
    clipPaths = sorted(path for path in arguments.clips.iterdir()
                       if path.is_file() and path.suffix.lower() in audioExtensions)
    if arguments.waves:
        wantedWaveNames = {line.strip().lower() for line in arguments.waves.read_text(encoding="utf-8-sig").splitlines()
                           if line.strip()}
        clipPaths = [path for path in clipPaths if path.stem.lower() in wantedWaveNames]
    if arguments.limit or arguments.minSeconds:
        shuffledClipPaths = clipPaths[:]
        random.Random(arguments.sampleSeed).shuffle(shuffledClipPaths)
        chosenClipPaths = []
        for clipPath in shuffledClipPaths:
            if arguments.limit and len(chosenClipPaths) >= arguments.limit:
                break
            if not arguments.minSeconds or measureDurationSeconds(clipPath) >= arguments.minSeconds:
                chosenClipPaths.append(clipPath)
        clipPaths = sorted(chosenClipPaths)
    return clipPaths


def buildVoiceSettings(arguments, takeNumber):
    stabilityValues = [float(value) for value in arguments.stability.split(",") if value.strip()]
    voiceSettings = {"stability": stabilityValues[(takeNumber - 1) % len(stabilityValues)],
                     "similarity_boost": arguments.similarity, "style": arguments.style}
    if arguments.speakerBoost:
        voiceSettings["use_speaker_boost"] = True
    return voiceSettings


def planTakeJobs(arguments, clipPaths):
    takeJobs = []
    for clipPath in clipPaths:
        waveFolder = arguments.out / clipPath.stem
        for takeNumber in range(1, arguments.takes + 1):
            if findExistingTake(waveFolder, f"elevenlabs_{takeNumber}"):
                continue
            takeJobs.append({"clipPath": clipPath, "waveFolder": waveFolder, "takeNumber": takeNumber,
                             "seed": arguments.baseSeed + takeNumber - 1,
                             "voiceSettings": buildVoiceSettings(arguments, takeNumber)})
    return takeJobs


def trimJobsToCreditBudget(takeJobs, maxCredits):
    keptTakeJobs = []
    plannedCredits = 0.0
    for takeJob in takeJobs:
        jobCredits = measureDurationSeconds(takeJob["clipPath"]) / 60 * creditsPerMinute
        if plannedCredits + jobCredits > maxCredits:
            break
        keptTakeJobs.append(takeJob)
        plannedCredits += jobCredits
    return keptTakeJobs


def buildMultipartBody(formFields, audioPath):
    boundary = uuid.uuid4().hex
    bodyParts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{fieldName}"\r\n\r\n{fieldValue}\r\n'.encode()
                 for fieldName, fieldValue in formFields.items()]
    bodyParts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="audio"; filename="{audioPath.name}"\r\n'
                     f'Content-Type: audio/wav\r\n\r\n'.encode())
    bodyParts.append(audioPath.read_bytes())
    bodyParts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(bodyParts), f"multipart/form-data; boundary={boundary}"


def requestConvertedAudio(arguments, apiKey, originalWavPath, seed, voiceSettings):
    formFields = {"model_id": arguments.model, "seed": str(seed), "voice_settings": json.dumps(voiceSettings)}
    requestBody, contentType = buildMultipartBody(formFields, originalWavPath)
    requestUrl = (f"{arguments.apiBaseUrl.rstrip('/')}/v1/speech-to-speech/{arguments.voiceId}"
                  f"?output_format={arguments.outputFormat}")
    retryDelaySeconds = 2.0
    for _ in range(7):
        httpRequest = urllib.request.Request(requestUrl, data=requestBody, method="POST",
                                             headers={"xi-api-key": apiKey, "Content-Type": contentType})
        try:
            with urllib.request.urlopen(httpRequest, timeout=180) as httpResponse:
                return httpResponse.read()
        except urllib.error.HTTPError as httpError:
            errorDetail = httpError.read().decode("utf-8", "replace")[:400]
            if "quota_exceeded" in errorDetail or httpError.code in (401, 402, 403):
                raise OutOfCreditsOrUnauthorized(f"HTTP {httpError.code}: {errorDetail}")
            if httpError.code != 429 and httpError.code < 500:
                raise RuntimeError(f"HTTP {httpError.code}: {errorDetail}")
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(retryDelaySeconds)
        retryDelaySeconds = min(retryDelaySeconds * 2, 60)
    raise RuntimeError("gave up after repeated rate limits or server errors")


def saveConvertedAudio(audioBytes, outputFormat, destinationStem):
    codecName = outputFormat.split("_")[0]
    destinationPath = destinationStem.with_suffix(outputExtensionByCodec.get(codecName, ".bin"))
    partialPath = destinationPath.with_name(destinationPath.name + ".part")
    if codecName == "pcm":
        with wave.open(str(partialPath), "wb") as wavWriter:
            wavWriter.setnchannels(1)
            wavWriter.setsampwidth(2)
            wavWriter.setframerate(int(outputFormat.split("_")[1]))
            wavWriter.writeframes(audioBytes)
    else:
        partialPath.write_bytes(audioBytes)
    partialPath.replace(destinationPath)
    return destinationPath


def runTakeJob(arguments, apiKey, takeJob):
    startTime = time.time()
    resultRow = {"wave": takeJob["clipPath"].stem, "take": takeJob["takeNumber"], "seed": takeJob["seed"],
                 "voiceSettings": json.dumps(takeJob["voiceSettings"]), "file": "", "error": ""}
    try:
        originalWavPath = ensureOriginalWav(takeJob["clipPath"], takeJob["waveFolder"])
        audioBytes = requestConvertedAudio(arguments, apiKey, originalWavPath, takeJob["seed"], takeJob["voiceSettings"])
        takeStem = takeJob["waveFolder"] / f"elevenlabs_{takeJob['takeNumber']}"
        resultRow["file"] = str(saveConvertedAudio(audioBytes, arguments.outputFormat, takeStem))
    except OutOfCreditsOrUnauthorized:
        raise
    except Exception as takeError:
        resultRow["error"] = str(takeError)[:500]
    resultRow["seconds"] = round(time.time() - startTime, 1)
    return resultRow


def appendTakeLog(outputFolder, resultRow):
    takeLogPath = outputFolder / "takes_log.csv"
    isNewTakeLog = not takeLogPath.exists()
    with takeLogPath.open("a", encoding="utf-8", newline="") as takeLogFile:
        takeLogWriter = csv.DictWriter(takeLogFile, fieldnames=takeLogColumns)
        if isNewTakeLog:
            takeLogWriter.writeheader()
        takeLogWriter.writerow(resultRow)


def parseArguments():
    argumentParser = argparse.ArgumentParser(description="Make ElevenLabs Voice Changer takes for a folder of clips.")
    argumentParser.add_argument("clips", type=Path)
    argumentParser.add_argument("-o", "--out", type=Path, required=True)
    argumentParser.add_argument("--engine", choices=["elevenlabs"], default="elevenlabs")
    argumentParser.add_argument("--voice-id", dest="voiceId", required=True)
    argumentParser.add_argument("--takes", type=int, default=3)
    argumentParser.add_argument("--limit", type=int)
    argumentParser.add_argument("--min-seconds", dest="minSeconds", type=float, default=0.0)
    argumentParser.add_argument("--sample-seed", dest="sampleSeed", type=int, default=1)
    argumentParser.add_argument("--waves", type=Path)
    argumentParser.add_argument("--model", default="eleven_multilingual_sts_v2")
    argumentParser.add_argument("--output-format", dest="outputFormat", default="mp3_44100_128")
    argumentParser.add_argument("--stability", default="0.75")
    argumentParser.add_argument("--similarity", type=float, default=0.75)
    argumentParser.add_argument("--style", type=float, default=0.0)
    argumentParser.add_argument("--speaker-boost", dest="speakerBoost", action="store_true")
    argumentParser.add_argument("--base-seed", dest="baseSeed", type=int, default=1000)
    argumentParser.add_argument("--el-workers", "--workers", dest="workers", type=int, default=2)
    argumentParser.add_argument("--max-credits", dest="maxCredits", type=float)
    argumentParser.add_argument("--yes", action="store_true")
    argumentParser.add_argument("--api-base-url", dest="apiBaseUrl", default="https://api.elevenlabs.io",
                                help=argparse.SUPPRESS)
    return argumentParser.parse_args()


def main():
    arguments = parseArguments()
    requireTool("ffmpeg")
    requireTool("ffprobe")
    apiKey = os.environ.get("ELEVENLABS_API_KEY")
    if not apiKey:
        sys.exit('set your key first:  $env:ELEVENLABS_API_KEY = "<your key>"')
    clipPaths = selectClips(arguments)
    if not clipPaths:
        sys.exit("no clips selected")
    arguments.out.mkdir(parents=True, exist_ok=True)
    takeJobs = planTakeJobs(arguments, clipPaths)
    alreadyDoneCount = len(clipPaths) * arguments.takes - len(takeJobs)
    jobsBeforeBudget = len(takeJobs)
    if arguments.maxCredits is not None:
        takeJobs = trimJobsToCreditBudget(takeJobs, arguments.maxCredits)
    billedMinutes = sum(measureDurationSeconds(takeJob["clipPath"]) for takeJob in takeJobs) / 60
    print(f"{len(clipPaths)} clips, {alreadyDoneCount} takes already done, {len(takeJobs)} to make"
          + (f" (budget allows {len(takeJobs)} of {jobsBeforeBudget}; run again later for the rest)"
             if len(takeJobs) < jobsBeforeBudget else ""))
    print(f"{billedMinutes:.1f} billed min = about {billedMinutes * creditsPerMinute:,.0f} credits "
          f"(about ${billedMinutes * dollarsPerMinute:,.2f} pay-as-you-go)")
    if billedMinutes > 5 and not arguments.yes and input("Continue? [y/N] ").strip().lower() != "y":
        sys.exit("nothing was sent")
    completedCount = 0
    failedCount = 0
    takeExecutor = ThreadPoolExecutor(max_workers=max(1, arguments.workers))
    try:
        pendingTakes = [takeExecutor.submit(runTakeJob, arguments, apiKey, takeJob) for takeJob in takeJobs]
        for finishedTake in as_completed(pendingTakes):
            resultRow = finishedTake.result()
            appendTakeLog(arguments.out, resultRow)
            completedCount += 1
            failedCount += bool(resultRow["error"])
            takeStatus = "ok" if not resultRow["error"] else "ERROR " + resultRow["error"][:120]
            print(f"[{completedCount}/{len(takeJobs)}] take {resultRow['take']} {resultRow['wave']}: {takeStatus}")
    except OutOfCreditsOrUnauthorized as stopReason:
        takeExecutor.shutdown(wait=False, cancel_futures=True)
        sys.exit(f"stopped: ElevenLabs refused the request ({stopReason}). Finished takes are kept; "
                 f"run the same command again to resume.")
    except KeyboardInterrupt:
        takeExecutor.shutdown(wait=False, cancel_futures=True)
        sys.exit("interrupted; run the same command again to resume")
    takeExecutor.shutdown()
    print(f"done: {completedCount - failedCount} takes made, {failedCount} errors (see takes_log.csv)")


if __name__ == "__main__":
    main()
