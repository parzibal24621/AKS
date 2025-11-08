#!/usr/bin/env python3
"""High-level API for answering text queries about a video using the AKS pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from llava.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IMAGE_TOKEN_INDEX,
)
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, tokenizer_image_token

from evaluation.llava_vid import LlavaVid
from feature_extract import (
    BlipOnnxPipeline,
    MODEL_VARIANTS as BLIP_MODEL_VARIANTS,
    detect_default_providers,
    extract_scores_for_video,
    sample_stride,
)
from frame_select import select_keyframes

LOGGER = logging.getLogger(__name__)


@dataclass
class KeyframeSelectionConfig:
    """Configuration for the adaptive keyframe selection module (AKS)."""

    max_num_frames: int = 64
    ratio: int = 1
    t1: float = 0.8
    t2: float = -100.0
    all_depth: int = 5


def _ensure_video_path(video_path: Path) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(f"Video path does not exist: {video_path}")
    if not video_path.is_file():
        raise ValueError(f"Video path is not a regular file: {video_path}")
    return video_path


def _get_video_fps(video_path: Path) -> float:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video for fps probing: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not fps or fps <= 0:
        LOGGER.warning("Video reported invalid FPS (%.2f); defaulting to 30.", fps)
        return 30.0
    return fps


class VideoQAEngine:
    """End-to-end engine to answer text queries about a video.

    The engine performs three stages:
      1. Text-conditioned frame scoring using BLIP-ITM (ONNX Runtime).
      2. Adaptive Keyframe Selection (AKS) to rank and prune frames.
      3. Multimodal reasoning with LLaVA-Video to generate text answers.
    """

    def __init__(
        self,
        *,
        blip_model_variant: str = "base",
        blip_providers: Optional[Sequence[str]] = None,
        blip_onnx_model: Optional[Path] = None,
        blip_metadata_json: Optional[Path] = None,
        blip_tokenizer_dir: Optional[Path] = None,
        selection_config: Optional[KeyframeSelectionConfig] = None,
        llava_pretrained: str = "./checkpoints/LLaVA-NeXT-Video-7B-Qwen2",
        llava_conv_template: str = "chatml_direct",
        llava_device: str = "cuda:0",
        llava_torch_dtype: str = "float16",
        llava_attn_implementation: Optional[str] = None,
        llava_force_sample: bool = False,
        llava_add_time_instruction: bool = True,
        llava_generation_kwargs: Optional[Dict] = None,
    ) -> None:
        self.selection_config = selection_config or KeyframeSelectionConfig()

        variant_key = blip_model_variant.lower()
        if variant_key not in BLIP_MODEL_VARIANTS:
            raise ValueError(f"Unsupported BLIP variant '{blip_model_variant}'. Available: {tuple(BLIP_MODEL_VARIANTS)}")
        variant = BLIP_MODEL_VARIANTS[variant_key]

        providers = list(blip_providers) if blip_providers else detect_default_providers()
        self._blip_pipeline = BlipOnnxPipeline(
            model_path=Path(blip_onnx_model) if blip_onnx_model else variant["onnx_model"],
            metadata_path=Path(blip_metadata_json) if blip_metadata_json else variant["metadata"],
            tokenizer_dir=Path(blip_tokenizer_dir) if blip_tokenizer_dir else variant["tokenizer"],
            providers=providers,
        )
        self._prompt_cache: Dict[str, Dict[str, np.ndarray]] = {}

        llava_kwargs = {
            "pretrained": llava_pretrained,
            "conv_template": llava_conv_template,
            "device": llava_device,
            "torch_dtype": llava_torch_dtype,
            "max_frames_num": self.selection_config.max_num_frames,
            "overwrite": False,
            "use_topk": True,
            "force_sample": llava_force_sample,
            "add_time_instruction": llava_add_time_instruction,
        }
        if llava_attn_implementation:
            llava_kwargs["attn_implementation"] = llava_attn_implementation

        self._llava = LlavaVid(**llava_kwargs)
        self._llava_generation_defaults = {
            "max_new_tokens": 256,
            "temperature": 0.0,
            "top_p": None,
            "num_beams": 1,
        }
        if llava_generation_kwargs:
            self._llava_generation_defaults.update(llava_generation_kwargs)

        LOGGER.info(
            "VideoQA engine ready | BLIP variant=%s | providers=%s | LLaVA=%s",
            variant_key,
            providers,
            llava_pretrained,
        )

    @property
    def blip_pipeline(self) -> BlipOnnxPipeline:
        return self._blip_pipeline

    @property
    def llava(self) -> LlavaVid:
        return self._llava

    def _tokenize_prompt(self, prompt: str) -> Dict[str, np.ndarray]:
        cached = self._prompt_cache.get(prompt)
        if cached is None:
            cached = self._blip_pipeline.preprocess_text(prompt)
            self._prompt_cache[prompt] = cached
        return cached

    def score_frames(self, video_path: Path, text_query: str) -> Tuple[Sequence[int], Sequence[float]]:
        """Compute BLIP ITM scores for the video given the text query."""
        video_path = _ensure_video_path(video_path)
        fps = _get_video_fps(video_path)
        stride = sample_stride(fps)
        text_inputs = self._tokenize_prompt(text_query)
        frame_indices, scores = extract_scores_for_video(
            self._blip_pipeline,
            text_inputs,
            video_path,
            stride,
        )
        if not frame_indices:
            raise RuntimeError(f"No frames were scored for video: {video_path}")
        return frame_indices, scores

    def select_keyframes(self, frame_indices: Sequence[int], scores: Sequence[float]) -> Sequence[int]:
        """Select keyframes using the AKS algorithm."""
        args = SimpleNamespace(
            max_num_frames=self.selection_config.max_num_frames,
            ratio=self.selection_config.ratio,
            t1=self.selection_config.t1,
            t2=self.selection_config.t2,
            all_depth=self.selection_config.all_depth,
        )
        selected = select_keyframes(list(scores), list(frame_indices), args)
        if not selected:
            LOGGER.warning(
                "AKS returned no frames; defaulting to top-%d by score.",
                min(self.selection_config.max_num_frames, len(frame_indices)),
            )
            sorted_pairs = sorted(zip(frame_indices, scores), key=lambda p: p[1], reverse=True)
            selected = [idx for idx, _ in sorted_pairs[: self.selection_config.max_num_frames]]
        return selected[: self.selection_config.max_num_frames]

    def _prepare_video_tensor(
        self,
        video_path: Path,
        keyframes: Sequence[int],
    ) -> Tuple[torch.Tensor, str, float, int]:
        doc = {"frame_idx": list(keyframes)}
        video, frame_time, video_duration = self._llava.load_video_index(
            str(video_path),
            self._llava.max_frames_num,
            self._llava.fps,
            doc,
            force_sample=self._llava.force_sample,
        )
        tensor = self._llava._image_processor.preprocess(video, return_tensors="pt")["pixel_values"].to(self._llava.device)
        if self._llava.torch_dtype == "bfloat16":
            tensor = tensor.bfloat16()
        else:
            tensor = tensor.half()
        num_frames = tensor.shape[0]
        return tensor, frame_time, video_duration, int(num_frames)

    def _build_prompt(
        self,
        prompt: str,
        frame_time: str,
        video_duration: float,
        num_frames: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, KeywordsStoppingCriteria, str]:
        question = prompt.strip()
        if self._llava.add_time_instruction:
            time_instruction = (
                f"The video lasts for {video_duration:.2f} seconds. "
                f"{num_frames} keyframes were selected at timestamps {frame_time}. "
                "Use this context to answer."
            )
            question = f"{time_instruction}\n{question}"

        if self._llava.model.config.mm_use_im_start_end:
            question = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question
        else:
            question = DEFAULT_IMAGE_TOKEN + "\n" + question

        conv = conv_templates[self._llava.conv_template].copy()
        conv.append_message(conv.roles[0], question)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()
        input_ids = tokenizer_image_token(prompt_text, self._llava.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self._llava.device)

        pad_token_id = (
            self._llava.tokenizer.pad_token_id
            if self._llava.tokenizer.pad_token_id is not None
            else self._llava.tokenizer.eos_token_id
        )
        attention_mask = input_ids.ne(pad_token_id).long().to(self._llava.device)

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        stopping = KeywordsStoppingCriteria([stop_str], self._llava.tokenizer, input_ids)

        return input_ids, attention_mask, stopping, prompt_text

    def _run_llava(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        video_tensor: torch.Tensor,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: Optional[float],
        num_beams: int,
        stopping: KeywordsStoppingCriteria,
    ) -> str:
        generation_kwargs = dict(
            inputs=input_ids,
            images=[video_tensor],
            attention_mask=attention_mask,
            modalities="video",
            use_cache=self._llava.use_cache,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=temperature > 0,
            temperature=temperature,
            top_p=top_p,
            stopping_criteria=[stopping],
        )
        with torch.inference_mode():
            output_ids = self._llava.model.generate(**generation_kwargs)
        answer = self._llava.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return answer

    def answer(
        self,
        video_path: str | Path,
        text_query: str,
        *,
        return_metadata: bool = False,
        generation_overrides: Optional[Dict] = None,
    ) -> str | Tuple[str, Dict]:
        """Answer the text_query using the video located at video_path.

        Args:
            video_path: Path to the local video file.
            text_query: User question(s) about the video content.
            return_metadata: When True, return a tuple of (answer, diagnostics).
            generation_overrides: Optional dict of overrides for LLaVA generation.

        Returns:
            The generated answer string, or (answer, metadata) if return_metadata is True.
        """
        video_path = _ensure_video_path(Path(video_path))

        frame_indices, scores = self.score_frames(video_path, text_query)
        selected_frames = self.select_keyframes(frame_indices, scores)

        video_tensor, frame_time, video_duration, num_processed_frames = self._prepare_video_tensor(video_path, selected_frames)
        input_ids, attention_mask, stopping, prompt_text = self._build_prompt(text_query, frame_time, video_duration, num_processed_frames)

        overrides = dict(self._llava_generation_defaults)
        if generation_overrides:
            overrides.update(generation_overrides)

        answer = self._run_llava(
            input_ids=input_ids,
            attention_mask=attention_mask,
            video_tensor=video_tensor,
            max_new_tokens=overrides["max_new_tokens"],
            temperature=overrides["temperature"],
            top_p=overrides["top_p"],
            num_beams=overrides["num_beams"],
            stopping=stopping,
        )

        if return_metadata:
            metadata = {
                "selected_frame_indices": list(selected_frames),
                "scored_frame_indices": list(frame_indices),
                "scores": list(scores),
                "frame_time": frame_time,
                "video_duration_seconds": video_duration,
                "num_frames_used": num_processed_frames,
                "prompt": text_query,
                "prompt_with_tokens": prompt_text,
            }
            return answer, metadata
        return answer


_DEFAULT_ENGINE: Optional[VideoQAEngine] = None


def get_default_engine() -> VideoQAEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = VideoQAEngine()
    return _DEFAULT_ENGINE


def answer_video_query(
    video_path: str | Path,
    text_query: str,
    *,
    engine: Optional[VideoQAEngine] = None,
    return_metadata: bool = False,
    generation_overrides: Optional[Dict] = None,
) -> str | Tuple[str, Dict]:
    """Convenience wrapper that uses a cached engine instance."""
    qa_engine = engine or get_default_engine()
    return qa_engine.answer(
        video_path=video_path,
        text_query=text_query,
        return_metadata=return_metadata,
        generation_overrides=generation_overrides,
    )
