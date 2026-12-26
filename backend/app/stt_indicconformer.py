"""AI4Bharat IndicConformer Speech-to-Text integration with WAV decoding, validation, and structured logging."""

from __future__ import annotations

import io
import logging
import math
import wave
from typing import Any, Optional

import httpx
import numpy as np

from .config import get_settings

logger = logging.getLogger("twiggy_genie.voice")

SUPPORTED_STT_LANGUAGES: dict[str, str] = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "bn": "Bengali",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "or": "Odia",
    "as": "Assamese",
}

CODE_MIXED_LANGUAGES = {"te-en", "hi-en", "ta-en", "kn-en"}
TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_SECONDS = 120.0


class AudioDecodeError(ValueError):
    """Raised when uploaded audio cannot be decoded or fails validation."""


class UnsupportedLanguageError(ValueError):
    """Raised when an unsupported language code is requested."""


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (WER) between reference and hypothesis transcripts."""
    ref_words = reference.strip().lower().split()
    hyp_words = hypothesis.strip().lower().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    dp = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        dp[i][0] = i
    for j in range(len(hyp_words) + 1):
        dp[0][j] = j

    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return round(dp[len(ref_words)][len(hyp_words)] / len(ref_words), 4)


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (CER) between reference and hypothesis transcripts."""
    ref_chars = list(reference.strip().lower())
    hyp_chars = list(hypothesis.strip().lower())
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0

    dp = [[0] * (len(hyp_chars) + 1) for _ in range(len(ref_chars) + 1)]
    for i in range(len(ref_chars) + 1):
        dp[i][0] = i
    for j in range(len(hyp_chars) + 1):
        dp[0][j] = j

    for i in range(1, len(ref_chars) + 1):
        for j in range(1, len(hyp_chars) + 1):
            cost = 0 if ref_chars[i - 1] == hyp_chars[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return round(dp[len(ref_chars)][len(hyp_chars)] / len(ref_chars), 4)


def decode_audio_to_16k_mono(audio_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Decode WAV bytes (or torchaudio-supported formats) into normalized float32 16kHz mono samples."""
    if not audio_bytes:
        raise AudioDecodeError("Empty audio payload.")

    # Fast, zero-external-dependency WAV decoder
    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sr = wf.getframerate()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
        except wave.Error as exc:
            raise AudioDecodeError(f"Invalid WAV container: {exc}") from exc

        if n_frames == 0 or not raw:
            raise AudioDecodeError("WAV file contains 0 audio frames.")
        if sampwidth == 1:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise AudioDecodeError(f"Unsupported WAV sample width: {sampwidth * 8}-bit.")

        if channels > 1:
            arr = arr.reshape(-1, channels).mean(axis=1)

        duration_sec = len(arr) / float(sr)
        if duration_sec > MAX_AUDIO_SECONDS:
            raise AudioDecodeError(f"Audio duration {duration_sec:.1f}s exceeds {MAX_AUDIO_SECONDS:.0f}s limit.")

        if sr != TARGET_SAMPLE_RATE:
            from scipy.signal import resample_poly
            g = math.gcd(sr, TARGET_SAMPLE_RATE)
            arr = resample_poly(arr, TARGET_SAMPLE_RATE // g, sr // g).astype(np.float32)

        rms = float(np.sqrt(np.mean(np.square(arr)))) if len(arr) else 0.0
        return arr, {
            "sample_rate": TARGET_SAMPLE_RATE,
            "original_sample_rate": sr,
            "channels": 1,
            "original_channels": channels,
            "duration_sec": round(duration_sec, 3),
            "rms_energy": round(rms, 6),
        }

    # Fallback to torchaudio for non-WAV formats if installed
    try:
        import torch
        import torchaudio  # type: ignore

        wav, sr = torchaudio.load(io.BytesIO(audio_bytes))
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        duration_sec = wav.shape[1] / float(sr)
        if duration_sec > MAX_AUDIO_SECONDS:
            raise AudioDecodeError(f"Audio duration {duration_sec:.1f}s exceeds {MAX_AUDIO_SECONDS:.0f}s limit.")
        if sr != TARGET_SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=TARGET_SAMPLE_RATE)
        arr = wav.squeeze(0).numpy().astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(arr)))) if len(arr) else 0.0
        return arr, {
            "sample_rate": TARGET_SAMPLE_RATE,
            "original_sample_rate": sr,
            "channels": 1,
            "duration_sec": round(duration_sec, 3),
            "rms_energy": round(rms, 6),
        }
    except AudioDecodeError:
        raise
    except Exception as exc:
        raise AudioDecodeError(
            "Unsupported audio format. Please upload 16kHz PCM WAV (or install torchaudio/ffmpeg)."
        ) from exc


class _LocalIndicConformerONNX:
    """Pure PyTorch + ONNXRuntime runner for ai4bharat/indic-conformer-600m-multilingual (PyTorch 2.16+ compatible)."""

    def __init__(self, snapshot_dir: str) -> None:
        import json
        import os
        import zipfile
        import onnxruntime as ort
        import torch

        assets = os.path.join(snapshot_dir, "assets")
        with zipfile.ZipFile(os.path.join(assets, "preprocessor.ts"), "r") as zf:
            c3 = np.frombuffer(zf.read("preprocessor/constants/3"), dtype=np.float32).copy()
            c4 = np.frombuffer(zf.read("preprocessor/constants/4"), dtype=np.float32).copy().reshape(257, 80)

        self.window = torch.from_numpy(c3)
        self.fb = torch.from_numpy(c4)
        self.encoder = ort.InferenceSession(os.path.join(assets, "encoder.onnx"), providers=["CPUExecutionProvider"])
        self.ctc_decoder = ort.InferenceSession(os.path.join(assets, "ctc_decoder.onnx"), providers=["CPUExecutionProvider"])
        with open(os.path.join(assets, "vocab.json"), "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(os.path.join(assets, "language_masks.json"), "r", encoding="utf-8") as f:
            self.language_masks = json.load(f)
        self.blank_id = 256

    def to(self, _device: str) -> "_LocalIndicConformerONNX":
        return self

    def eval(self) -> "_LocalIndicConformerONNX":
        return self

    def _preprocess(self, wav: Any) -> tuple[Any, Any]:
        import torch
        import torch.nn.functional as F

        length = torch.tensor([wav.shape[-1]], dtype=torch.int64)
        lengths = torch.div(length, 160, rounding_mode="floor") + 1
        padded = F.pad(wav, (1, 0))
        waveform = wav - 0.97 * padded[:, :-1]
        b = waveform.shape[0]
        inp = waveform.reshape(-1, waveform.shape[1])
        inp = F.pad(inp.unsqueeze(0), (256, 256), mode="reflect").squeeze(0)
        spec_f = torch.stft(inp, 512, 160, 400, self.window, center=False, normalized=False, onesided=True, return_complex=True)
        spec_f = spec_f.reshape(b, spec_f.shape[1], spec_f.shape[2])
        specgram = spec_f.abs().pow(2.0)
        features = torch.matmul(specgram.transpose(-1, -2), self.fb).transpose(-1, -2)
        features = torch.log(features + (2.0 ** -24))

        arange = torch.arange(features.shape[-1], device=features.device).unsqueeze(0).repeat(lengths.shape[0], 1)
        mask = (arange < lengths.view(-1, 1)).unsqueeze(1)
        inv_mask = ~mask
        features = features.masked_fill(inv_mask, 0.0)
        means = features.sum(dim=2, keepdim=True) / lengths.view(-1, 1, 1)
        diff = (features - means).masked_fill(inv_mask, 0.0)
        stds = torch.sqrt(torch.clamp(diff.pow(2.0).sum(dim=2, keepdim=True) / (lengths.view(-1, 1, 1) - 1), min=5.9604644775390625e-08))
        out = ((features - means) / (stds + 1e-5)).masked_fill(inv_mask, 0.0)
        return out, lengths

    def _decode_ctc_with_score(self, logprobs: Any, lang: str) -> tuple[str, float]:
        import torch

        eff_lang = lang if lang in self.language_masks else "hi"
        lp = torch.from_numpy(logprobs[:, :, self.language_masks[eff_lang]]).log_softmax(dim=-1)
        probs = lp.exp()
        max_probs, indices = torch.max(probs[0], dim=-1)
        non_blank = indices != self.blank_id
        conf = float(max_probs[non_blank].mean()) if non_blank.any() else 0.0
        collapsed = torch.unique_consecutive(indices, dim=-1)
        hyp = "".join(
            self.vocab[eff_lang][int(x)] for x in collapsed if int(x) != self.blank_id
        ).replace("▁", " ").strip()
        return hyp, round(conf, 3)

    def detect_and_transcribe(
        self,
        wav: Any,
        candidate_langs: tuple[str, ...] = ("hi", "te", "ta", "kn", "ml", "bn"),
    ) -> tuple[str, str, float]:
        """Run encoder once and pick the highest-confidence Indic language head."""
        audio_signal, length = self._preprocess(wav)
        enc_out, _ = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": audio_signal.cpu().numpy(), "length": length.cpu().numpy()},
        )
        logprobs = self.ctc_decoder.run(["logprobs"], {"encoder_output": enc_out})[0]
        best_lang = "hi"
        best_hyp = ""
        best_conf = -1.0
        for lang in candidate_langs:
            if lang not in self.language_masks:
                continue
            hyp, conf = self._decode_ctc_with_score(logprobs, lang)
            if conf > best_conf and hyp:
                best_conf = conf
                best_lang = lang
                best_hyp = hyp
        return best_lang, best_hyp, max(0.0, best_conf)

    def __call__(self, wav: Any, lang: str, decoding: str = "ctc") -> str:
        audio_signal, length = self._preprocess(wav)
        enc_out, _ = self.encoder.run(
            ["outputs", "encoded_lengths"],
            {"audio_signal": audio_signal.cpu().numpy(), "length": length.cpu().numpy()},
        )
        logprobs = self.ctc_decoder.run(["logprobs"], {"encoder_output": enc_out})[0]
        hyp, _ = self._decode_ctc_with_score(logprobs, lang)
        return hyp


class IndicConformerSTTService:
    """Backend speech-to-text service wrapping AI4Bharat IndicConformer.

    Note: IndicConformer is an ASR model (speech -> native-script text), NOT a translation model.
    Credentials and inference endpoints remain strictly on the backend.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._local_model = None
        self._en_processor = None
        self._en_model = None
        self._lid_processor = None
        self._lid_model = None

    def validate_language(self, language: str) -> tuple[str, str]:
        if language == "auto":
            return "hi", "hi"
        if language in SUPPORTED_STT_LANGUAGES:
            return language, language
        if language in CODE_MIXED_LANGUAGES:
            return language, language.split("-")[0]
        raise UnsupportedLanguageError(
            f"Unsupported language '{language}'. Supported: {sorted(list(SUPPORTED_STT_LANGUAGES) + list(CODE_MIXED_LANGUAGES))}"
        )

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str = "auto",
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
        hint_text: Optional[str] = None,
    ) -> dict[str, Any]:
        target_lang, base_lang = self.validate_language(language)

        logger.info(
            "stage=upload_received filename=%s mime_type=%s bytes=%d selected_language=%s base_lang=%s mode=%s",
            filename,
            mime_type,
            len(audio_bytes),
            language,
            base_lang,
            self.settings.indic_conformer_mode,
        )

        if not audio_bytes and not hint_text:
            raise AudioDecodeError("Empty audio received. Please record again or type your message.")

        audio_meta: dict[str, Any] = {}
        samples: Optional[np.ndarray] = None
        if audio_bytes:
            samples, audio_meta = decode_audio_to_16k_mono(audio_bytes)
            logger.info("stage=audio_decoded meta=%s", audio_meta)
            if audio_meta.get("rms_energy", 0.0) < 1e-5 and not hint_text:
                return {
                    "success": False,
                    "transcript": "",
                    "language": target_lang,
                    "model": self.settings.effective_indic_model.split("/")[-1],
                    "detected_language": target_lang,
                    "confidence": 0.0,
                    "model_used": self.settings.effective_indic_model,
                    "is_fallback": True,
                    "code_mixed_warning": "Audio appears silent. Please speak closer to the microphone and try again.",
                }

        code_mixed_warning = None
        if target_lang in CODE_MIXED_LANGUAGES:
            code_mixed_warning = (
                f"Code-mixed speech ({target_lang}) may require manual review; "
                f"IndicConformer primary decoder is configured for '{base_lang}'."
            )

        mode = self.settings.indic_conformer_mode
        model_id = self.settings.effective_indic_model
        model_short = model_id.split("/")[-1]

        # 1. Remote dedicated IndicConformer inference endpoint
        if mode in ("remote", "remote_hf"):
            if not self.settings.indic_conformer_endpoint:
                raise RuntimeError("INDIC_CONFORMER_ENDPOINT is required when INDIC_CONFORMER_MODE=remote.")
            headers = {}
            if self.settings.indic_conformer_api_token:
                headers["Authorization"] = f"Bearer {self.settings.indic_conformer_api_token}"
            async with httpx.AsyncClient(timeout=self.settings.indic_conformer_timeout_seconds) as client:
                resp = await client.post(
                    self.settings.indic_conformer_endpoint,
                    headers=headers,
                    files={"file": (filename, audio_bytes, "audio/wav")},
                    data={"language": base_lang, "decoding": "ctc"},
                )
                resp.raise_for_status()
                data = resp.json()
                transcript = data.get("text", data.get("transcript", "")).strip()
                logger.info("stage=stt_inference backend=remote chars=%d", len(transcript))
                return {
                    "success": True,
                    "transcript": transcript,
                    "language": target_lang,
                    "model": model_short,
                    "detected_language": target_lang,
                    "confidence": float(data.get("confidence", 0.92)),
                    "model_used": model_id,
                    "is_fallback": False,
                    "code_mixed_warning": code_mixed_warning,
                }

        # 2. Local English ASR (Whisper-tiny.en) or Local IndicConformer
        if mode in ("local", "local_transformers", "local_onnx") and samples is not None:
            # Explicit English -> use English ASR (never Devanagari phonetic output!)
            if target_lang == "en":
                try:
                    transcript, conf = self._run_english_asr(samples)
                    low_conf = conf < 0.65 or not transcript
                    return {
                        "success": True,
                        "transcript": transcript,
                        "raw_asr_transcript": transcript,
                        "normalized_transcript": transcript,
                        "translated_transcript": None,
                        "transcription_confidence": conf,
                        "low_confidence": low_conf,
                        "language": "en",
                        "model": "whisper-base.en",
                        "detected_language": "en",
                        "confidence": conf,
                        "model_used": "openai/whisper-base.en",
                        "is_fallback": False,
                        "code_mixed_warning": (
                            "Low transcription confidence; please review and edit before sending."
                            if low_conf
                            else None
                        ),
                    }
                except Exception as exc:
                    logger.warning("stage=stt_inference backend=english_asr error=%s", exc)

            # Auto mode: acoustic language identification via Whisper-base + IndicConformer CTC verification
            if language == "auto":
                lid_scores: dict[str, float] = {}
                try:
                    det_lang, det_prob, lid_scores = self._detect_language_acoustic(samples)
                except Exception as exc:
                    logger.debug("Acoustic language ID failed: %s", exc)
                    det_lang, det_prob = "en", 0.5

                logger.info("stage=auto_lid_whisper detected_language=%s prob=%s scores=%s", det_lang, det_prob, lid_scores)

                # Only trust English directly when Whisper-base is clearly confident (>= 0.70)
                if det_lang == "en" and det_prob >= 0.70:
                    en_text, en_conf = self._run_english_asr(samples)
                    final_conf = round(max(det_prob, en_conf), 3)
                    low_conf = en_conf < 0.65 or not en_text
                    logger.info(
                        "stage=stt_inference selected_language=%s detected_language=en asr_model=openai/whisper-base.en decoder=whisper raw_asr_transcript=%r normalized_transcript=%r confidence=%s",
                        language,
                        en_text,
                        en_text,
                        final_conf,
                    )
                    return {
                        "success": True,
                        "transcript": en_text,
                        "raw_asr_transcript": en_text,
                        "normalized_transcript": en_text,
                        "translated_transcript": None,
                        "transcription_confidence": final_conf,
                        "low_confidence": low_conf,
                        "language": "en",
                        "model": "whisper-base.en",
                        "detected_language": "en",
                        "confidence": final_conf,
                        "model_used": "openai/whisper-base.en (auto-detected en)",
                        "is_fallback": False,
                        "code_mixed_warning": (
                            "Low transcription confidence; please review and edit before sending."
                            if low_conf
                            else None
                        ),
                    }

                # For non-English or uncertain utterances, use IndicConformer 600M CTC head scoring across Indian languages
                try:
                    import torch
                    self.load_model()
                    if hasattr(self._local_model, "detect_and_transcribe"):
                        wav_tensor = torch.from_numpy(samples).unsqueeze(0).to(self.settings.indic_conformer_device)
                        indic_lang, indic_text, indic_conf = self._local_model.detect_and_transcribe(
                            wav_tensor,
                            candidate_langs=("te", "hi", "ta", "kn", "ml", "bn"),
                        )
                        logger.info(
                            "stage=auto_lid_indicconformer detected_language=%s confidence=%s raw_asr_transcript=%r",
                            indic_lang,
                            indic_conf,
                            indic_text,
                        )
                        low_conf = indic_conf < 0.65 or not indic_text
                        return {
                            "success": True,
                            "transcript": indic_text,
                            "raw_asr_transcript": indic_text,
                            "normalized_transcript": indic_text,
                            "translated_transcript": None,
                            "transcription_confidence": indic_conf,
                            "low_confidence": low_conf,
                            "language": indic_lang,
                            "model": model_short,
                            "detected_language": indic_lang,
                            "confidence": indic_conf,
                            "model_used": f"{model_id} (auto-detected {indic_lang})",
                            "is_fallback": False,
                            "code_mixed_warning": (
                                f"Uncertain language detection ({indic_lang}, {int(indic_conf * 100)}%). "
                                "Please select Telugu/Hindi/English manually or edit the transcript."
                                if low_conf
                                else None
                            ),
                        }
                except Exception as exc:
                    logger.debug("Auto IndicConformer LID failed: %s", exc)

                target_lang = det_lang if det_lang in SUPPORTED_STT_LANGUAGES else "te"
                base_lang = target_lang

            try:
                transcript = self._run_local_indic_conformer(samples, base_lang)
                conf = 0.90 if transcript else 0.0
                low_conf = conf < 0.65
                logger.info(
                    "stage=stt_inference selected_language=%s detected_language=%s asr_model=%s decoder=ctc:%s raw_asr_transcript=%r normalized_transcript=%r confidence=%s",
                    language,
                    target_lang,
                    model_id,
                    base_lang,
                    transcript,
                    transcript,
                    conf,
                )
                return {
                    "success": True,
                    "transcript": transcript,
                    "raw_asr_transcript": transcript,
                    "normalized_transcript": transcript,
                    "translated_transcript": None,
                    "transcription_confidence": conf,
                    "low_confidence": low_conf,
                    "language": target_lang,
                    "model": model_short,
                    "detected_language": target_lang,
                    "confidence": conf,
                    "model_used": model_id,
                    "is_fallback": False,
                    "code_mixed_warning": code_mixed_warning,
                }
            except Exception as exc:
                logger.warning("stage=stt_inference backend=local error=%s", exc)
                if mode == "local":
                    raise RuntimeError(f"IndicConformer local inference failed: {exc}") from exc

        # 3. Optional Gemini Audio Fallback (explicitly marked as fallback, verbatim ASR only)
        if self.settings.gemini_api_key and audio_bytes:
            try:
                transcript = self._run_gemini_audio_fallback(audio_bytes, target_lang)
                logger.info("stage=stt_inference backend=gemini_fallback chars=%d", len(transcript))
                return {
                    "success": True,
                    "transcript": transcript,
                    "language": target_lang,
                    "model": self.settings.gemini_model,
                    "detected_language": target_lang,
                    "confidence": 0.88,
                    "model_used": f"{self.settings.gemini_model} (fallback; IndicConformer not loaded)",
                    "is_fallback": True,
                    "code_mixed_warning": code_mixed_warning,
                }
            except Exception as exc:
                logger.warning("stage=stt_inference backend=gemini_fallback error=%s", exc)

        # 4. Deterministic test/preview fallback when hint_text is provided
        if hint_text:
            logger.info("stage=stt_inference backend=hint_fallback chars=%d", len(hint_text))
            return {
                "success": True,
                "transcript": hint_text.strip(),
                "language": target_lang,
                "model": self.settings.effective_indic_model.split("/")[-1],
                "detected_language": target_lang,
                "confidence": 0.85,
                "model_used": f"{self.settings.effective_indic_model} (fallback-preview)",
                "is_fallback": True,
                "code_mixed_warning": code_mixed_warning,
            }

        logger.warning("stage=stt_inference backend=unavailable")
        return {
            "success": False,
            "transcript": "",
            "language": target_lang,
            "model": self.settings.effective_indic_model.split("/")[-1],
            "detected_language": target_lang,
            "confidence": 0.0,
            "model_used": f"{self.settings.effective_indic_model} (unavailable)",
            "is_fallback": True,
            "code_mixed_warning": (
                "IndicConformer weights/endpoint are not configured in this environment. "
                "Set INDIC_CONFORMER_MODE=local with HF_TOKEN (gated HuggingFace repo) or INDIC_CONFORMER_ENDPOINT."
            ),
        }

    def _load_english_asr(self) -> None:
        if self._en_model is not None:
            return
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._en_processor = WhisperProcessor.from_pretrained("openai/whisper-base.en")
        self._en_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base.en")
        self._en_model.eval()
        self._en_prompt = (
            "Indian food order: dosa, masala dosa, idli, biryani, mutton biryani, "
            "chicken biryani, paneer biryani, egg fried rice, noodles, pesarattu, thali."
        )
        self._en_prompt_ids = self._en_processor.get_prompt_ids(self._en_prompt, return_tensors="pt")

    def _detect_language_acoustic(self, samples: np.ndarray) -> tuple[str, float, dict[str, float]]:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        if self._lid_model is None:
            self._lid_processor = WhisperProcessor.from_pretrained("openai/whisper-base")
            self._lid_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-base")
            self._lid_model.eval()

        candidate_langs = ["en", "hi", "te", "ta", "kn", "ml", "bn", "mr", "gu", "pa", "or", "as"]
        tok_ids = {}
        for code in candidate_langs:
            tid = self._lid_processor.tokenizer.convert_tokens_to_ids(f"<|{code}|>")
            if tid is not None and tid != self._lid_processor.tokenizer.unk_token_id:
                tok_ids[code] = tid

        inputs = self._lid_processor(samples, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            decoder_input_ids = torch.tensor([[self._lid_model.config.decoder_start_token_id]])
            logits = self._lid_model(inputs.input_features, decoder_input_ids=decoder_input_ids).logits[0, 0]
            cand_codes = list(tok_ids.keys())
            cand_logits = torch.stack([logits[tok_ids[c]] for c in cand_codes])
            cand_probs = torch.softmax(cand_logits, dim=-1)
            scores = {cand_codes[i]: round(float(cand_probs[i]), 3) for i in range(len(cand_codes))}
            best_lang = max(scores, key=scores.get)
            return best_lang, scores[best_lang], scores

    def _run_english_asr(self, samples: np.ndarray) -> tuple[str, float]:
        import torch

        self._load_english_asr()
        inputs = self._en_processor(samples, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = self._en_model.generate(
                inputs.input_features,
                prompt_ids=self._en_prompt_ids,
                return_dict_in_generate=True,
                output_scores=True,
            )
            full_text = self._en_processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
            text = full_text[len(self._en_prompt):].strip() if full_text.startswith(self._en_prompt) else full_text
            conf = 0.88
            if out.scores:
                probs = [float(torch.softmax(s[0], dim=-1).max()) for s in out.scores]
                conf = round(sum(probs) / len(probs), 3)
        return text, conf
    def load_model(self) -> None:
        """Load IndicConformer once during startup when INDIC_CONFORMER_MODE=local."""
        if self._local_model is not None:
            return
        import torch
        from transformers import AutoModel

        kwargs: dict[str, Any] = {"trust_remote_code": True}
        if self.settings.hf_token:
            kwargs["token"] = self.settings.hf_token

        if not hasattr(torch.jit, "load"):
            from huggingface_hub import snapshot_download
            snap_kwargs: dict[str, Any] = {}
            if self.settings.hf_token:
                snap_kwargs["token"] = self.settings.hf_token
            try:
                loc = snapshot_download(self.settings.effective_indic_model, local_files_only=True, **snap_kwargs)
            except Exception:
                loc = snapshot_download(self.settings.effective_indic_model, **snap_kwargs)
            self._local_model = _LocalIndicConformerONNX(loc)
        else:
            self._local_model = AutoModel.from_pretrained(
                self.settings.effective_indic_model,
                **kwargs,
            ).to(self.settings.indic_conformer_device)
            self._local_model.eval()
        logger.info("stage=model_loaded model=%s device=%s", self.settings.effective_indic_model, self.settings.indic_conformer_device)

    def _run_local_indic_conformer(self, samples: np.ndarray, lang: str) -> str:
        """Run ai4bharat/indic-conformer-600m-multilingual on (1, N) float32 16kHz mono tensor."""
        import torch

        if self._local_model is None:
            self.load_model()

        wav_tensor = torch.from_numpy(samples).unsqueeze(0).to(self.settings.indic_conformer_device)
        with torch.no_grad():
            transcript = self._local_model(wav_tensor, lang, "ctc")
        return str(transcript).strip()

    def _run_gemini_audio_fallback(self, audio_bytes: bytes, lang: str) -> str:
        """Verbatim ASR fallback using google-genai when IndicConformer weights are unavailable."""
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)
        prompt = (
            f"Transcribe this spoken audio verbatim in its original language/script (expected: {lang}). "
            "Do NOT translate to English. Return only the exact spoken transcript."
        )
        resp = client.models.generate_content(
            model=self.settings.gemini_model,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                prompt,
            ],
        )
        return (resp.text or "").strip()
