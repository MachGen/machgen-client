from __future__ import annotations

from enum import StrEnum
from fractions import Fraction
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_WIRE_MODEL_CONFIG = ConfigDict(extra="ignore", frozen=True)


class TaskStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    # Generation + upload both done; task_output is populated. Terminal.
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class VideoConfig(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    fps: int | None = Field(
        default=None,
        description="Video frames per second. If omitted the default FPS would be used based on the model.",
    )
    duration_secs: int | None = Field(
        default=None,
        description=(
            "Video duration in seconds. Where a surface allows it, -1 asks the "
            "model to determine the length from the request, such as matching a "
            "reference clip or selecting a smart output duration. Allowed values "
            "are enforced by the synced capability contract. "
            "Omit when num_frames is set. Optional for A2V and GUIDED_UPSCALE requests."
        ),
    )
    num_frames: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Video length as a frame count, an alternative to duration_secs. "
            "Send exactly one of the two. The model renders the nearest frame "
            "count it supports. Response metadata reports the delivered frame "
            "count, which can be smaller when the output is trimmed. "
            "Optional for A2V and GUIDED_UPSCALE requests."
        ),
    )
    height: int | None = Field(
        default=None,
        description=(
            "Output height in pixels. Required for generation (a missing height "
            "is rejected at submit). For UPSCALE on a video upscale model this "
            "is the target resolution tier - the output's shorter side - and "
            "both output dimensions are derived from the source, preserving "
            "its aspect ratio."
        ),
    )
    width: int | None = Field(
        default=None,
        description="Output width in pixels.",
    )
    aspect_ratio: str | None = Field(
        default=None,
        description=(
            "Output aspect ratio. The model capability contract declares the "
            "omission default; most models use 16:9, while source-aware models "
            "may use adaptive. "
            "The width of the output will be updated to match the height based on the aspect ratio, "
            "rounded up to the nearest integer. "
        ),
    )
    resolution: Literal["1K", "2K"] | None = Field(
        default=None,
        description=(
            "Upscale target by pixel count: '1K' matches 1920x1080 and '2K' "
            "matches 2560x1440. Keeps the source aspect ratio. Use instead of height."
        ),
    )
    bitrate_mode: str | None = Field(
        default=None,
        description=(
            "Encode quality for the delivered video: 'standard' or 'high'. "
            "Supported for Seedance-2.0 and Seedance-2.0-Fast. "
            "Omitted -> the vendor default."
        ),
    )
    dynamic_range: str | None = Field(
        default=None,
        description=(
            "Output dynamic range for the delivered video: 'sdr' or 'hdr' (10-bit HDR). "
            "'hdr' is supported only on models and resolutions that declare HDR support "
            "(such as Kling-v4 at 1080p and 2160p). "
            "Omitted -> 'sdr'."
        ),
    )
    infer_steps: int | None = Field(
        default=None,
        description=(
            "Number of denoising / inference steps. Higher values trade more "
            "compute for potentially finer detail. This is a best-effort match: "
            "if the model does not support it the model default "
            "is used. "
        ),
    )
    audio: bool | None = Field(
        default=None,
        description=(
            "Whether the video should include audio. "
            "**Note:** some models do not support audio, "
            "or the audio is always on (e.g. Veo 3.1). "
            "In those cases this field has no effect."
        ),
    )
    sharpen: bool = Field(
        default=False,
        description=(
            "Sharpen the output on MiniMax-H3 (480p/768p/2K), or the reference "
            "image on supported models. Off by default."
        ),
    )
    face_refinement: Literal["on", "off", "auto"] | None = Field(
        default=None,
        description=(
            "Refine the speaker's face on supported models: 'on', 'off', or 'auto' "
            "(the model decides from the reference image). Omitted -> 'auto'."
        ),
    )
    guidance_scale: list[float] | None = Field(
        default=None,
        description=(
            "Classifier-free guidance scale(s). Controls how strongly the output "
            "adheres to the prompt: higher values follow the prompt more closely "
            "at the cost of diversity. If the model supports multiple guidance "
            "scales, these will be applied in a sequence (e.g. per stage or per "
            "denoising phase). This is a best-effort match: if the model does "
            "not support it, or does not support the number of scales provided, "
            "the model default is used. "
        ),
    )

    # Accept the legacy scalar shape from tasks stored before guidance_scale
    # became a list, so old rows keep loading after the schema change.
    multi_prompt: list[str] | None = Field(
        default=None,
        description=(
            "Per-segment prompts. Kling Video 3.0 and Omni: 1-6 shots, paired 1:1 "
            "with `shot_durations` (`shot_type` 'customize'). On supported models "
            "with fixed windows, one prompt per window, the last one repeating. "
            "The top-level `prompt` is ignored when this is set."
        ),
    )
    shot_type: str | None = Field(
        default=None,
        description=(
            "Enables Kling Video 3.0 or Omni multi-shot. 'customize' splits the "
            "video into the shots given by `multi_prompt` + `shot_durations`; "
            "'intelligence' derives the shots from the single `prompt`. Omitted "
            "-> single-shot."
        ),
    )
    shot_durations: list[int] | None = Field(
        default=None,
        description=(
            "Per-shot durations in seconds for `shot_type` 'customize'; one per "
            "`multi_prompt` entry, each >= 1, summing to `duration_secs`."
        ),
    )
    negative_prompt: str | None = Field(
        default=None,
        description=(
            "What the video should avoid. **Kling-v3 only.** Omitted -> the "
            "vendor default ('blur, distort, and low quality')."
        ),
    )
    audio_source: Literal["native", "original"] | None = Field(
        default=None,
        description=(
            "Kling 4.0 and Flash generate sound by default (`native`). Use `original` "
            "to keep the first video's audio. Original audio cannot be combined with "
            "`voice_references`. Omit this field when `audio` is false."
        ),
    )
    image_roles: (
        list[Literal["first_frame", "middle_frame", "last_frame", "reference_image"]]
        | None
    ) = Field(
        default=None,
        description=(
            "For Kling 4.0 R2V, give one role per entry in `src_image_urls`, with frames "
            "in playback order. Flash accepts only `first_frame` and `reference_image`. "
            "Omit `keyframe_indices` when using roles."
        ),
    )
    voice_references: dict[str, str] | None = Field(
        default=None,
        description=(
            "For Kling 4.0 R2V, map up to three distinct names to voice IDs. "
            "For example, use `narrator` as the key and `@narrator` in the prompt. "
            "Unavailable on Flash."
        ),
    )
    watermark: bool | None = Field(
        default=None,
        description="Set to true on Kling 4.0 or Flash to receive only the watermarked video.",
    )
    element_ids: list[int] | None = Field(
        default=None,
        description=(
            "Ordered Kling library element IDs. Use up to three on Kling 3.0 and Omni "
            "or seven on Kling 4.0 and Flash. Pair each ID with an `element_handles` entry."
        ),
    )
    element_handles: list[str] | None = Field(
        default=None,
        description=(
            "Names in the same order as `element_ids`. For example, use `actor` "
            "in this list and `@actor` in the prompt."
        ),
    )

    @field_validator("guidance_scale", mode="before")
    @classmethod
    def _coerce_scalar_guidance_scale(cls, v: object) -> object:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return [float(v)]
        return v

    @field_validator("resolution", mode="before")
    @classmethod
    def _normalize_resolution(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


class ImageReasoningOptions(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    effort: (
        Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None
    ) = Field(
        default=None,
        description="Reasoning effort for the vector author. Omit to use its default.",
    )


class VectorOutputOptions(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    model: str = Field(
        min_length=1,
        description="Model used to author the SVG from the generated reference image.",
    )
    reasoning: ImageReasoningOptions | None = Field(
        default=None, description="Optional reasoning settings for the vector author."
    )


# An A2V video's length follows its audio and a Guided Upscale's its source
# video, so they may leave both out.
_SOURCE_LENGTH_TASK_TYPES = frozenset({"A2V", "GUIDED_UPSCALE"})


def check_video_length(task_type: str | None, config: VideoConfig | None) -> None:
    if config is None:
        return
    given = (config.duration_secs is not None) + (config.num_frames is not None)
    if given > 1 or (given == 0 and task_type not in _SOURCE_LENGTH_TASK_TYPES):
        raise ValueError(
            "video_config: set exactly one of duration_secs and num_frames"
        )


def _default_layer_prompt(value):
    if isinstance(value, dict) and "prompt" not in value:
        output = value.get("image_output")
        if (isinstance(output, dict) and output.get("layers") is not None) or (
            isinstance(output, ImageOutputOptions) and output.layers is not None
        ):
            return {**value, "prompt": ""}
    return value


class ImageLayerOptions(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    max_images: int = Field(
        default=30,
        ge=2,
        le=100,
        strict=True,
        description="Output count ceiling, including the base image. Fewer images may be returned.",
    )
    text_recognition: bool = Field(
        default=False, description="Request text and styling for regular text layers."
    )


class ImageBoundingBox(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    absolute: tuple[int, int, int, int] = Field(
        description="[left, top, right, bottom] in base-image pixels."
    )
    normalized: tuple[int, int, int, int] = Field(
        description="The same box scaled to integer coordinates from 0 to 1000."
    )


class ImageTextStyle(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    similar_font_family: str | None = Field(
        default=None,
        description="Estimated font family, or unknown; an exact match is not guaranteed.",
    )
    foreground_color: str | None = Field(
        default=None, description="Text color as #RRGGBB, without alpha."
    )
    bold: bool = Field(default=False, description="Recognized bold styling.")
    italic: bool = Field(
        default=False, description="Slanted glyphs, excluding rotation or perspective."
    )
    underline: bool = Field(
        default=False, description="Text underline, excluding decorative lines."
    )
    strikethrough: bool = Field(default=False, description="Recognized strikethrough.")
    shadow: bool = Field(
        default=False, description="Visible shadow or glow, excluding antialiasing."
    )
    translucent: bool = Field(
        default=False, description="Background shows through the text ink."
    )


class ImageTextRun(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    text: str = Field(description="Text segment with consistent styling.")
    style: ImageTextStyle | None = Field(
        default=None,
        description="Estimated visual attributes, not original design-file properties.",
    )


class ImageTextLine(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    bounding_box: ImageBoundingBox = Field(
        description="Line position on the base image."
    )
    runs: list[ImageTextRun] = Field(description="Text segments in reading order.")


class ImageTextRecognition(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    text: str = Field(description="Combined recognized text.")
    lines: list[ImageTextLine] = Field(
        description="Recognized lines with placement and styles."
    )


class ImageLayerMetadata(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    z_index: int = Field(
        ge=0, description="Stacking order; zero identifies the base image."
    )
    bounding_box: ImageBoundingBox | None = Field(
        default=None, description="Layer placement relative to the base image."
    )
    name: str = Field(default="", description="Model-generated layer name.")
    description: str = Field(
        default="", description="Model-generated layer description."
    )
    text_recognition: ImageTextRecognition | None = Field(
        default=None,
        description="OCR when requested and available for this text layer.",
    )


class MediaResolutions(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    images: list[Literal["low", "medium", "high", "ultra_high"] | None] | None = Field(
        default=None,
        description="One setting per source image in order. Use null to inherit media_resolution.",
    )
    videos: list[Literal["low", "medium", "high"] | None] | None = Field(
        default=None,
        description="One setting per video, followed by any linked video. Use null to inherit media_resolution.",
    )
    files: list[Literal["low", "medium", "high"] | None] | None = Field(
        default=None,
        description="One setting per document. Use null for plain text and to inherit media_resolution for PDFs.",
    )


class SearchOptions(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    web: bool = Field(
        default=False, description="Allow web searches to inform the generated image."
    )
    image: bool = Field(
        default=False,
        description="Allow image searches for visual references. Link to each source page when displaying results.",
    )


class ImageOutputOptions(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    include_text: bool | None = Field(
        default=None,
        description="Deliver visible text and image references in output_parts, including text-only replies. Omit to require an image. This cannot force the model to write text.",
    )
    include_thoughts: bool | None = Field(
        default=None,
        description="Request optional reasoning summaries in thought_summaries. Omitting summaries does not disable reasoning or its token cost.",
    )
    max_images: int | None = Field(
        default=None,
        ge=1,
        le=10,
        strict=True,
        description="Maximum number of related images to deliver from one task. The model may return fewer. This does not limit token usage. Omit for SVG, layer extraction or multiple independent tasks.",
    )

    partial_images: int | None = Field(
        default=None,
        ge=0,
        le=3,
        strict=True,
        description="Maximum number of intermediate image previews, from 0 to 3. Supported raster models may return fewer previews. Each generated preview is billed separately from the final image.",
    )

    svg: VectorOutputOptions | None = Field(
        default=None, description="Optional author settings for SVG output."
    )

    layers: ImageLayerOptions | None = Field(
        default=None,
        description="Decompose one reference image into a base image and layers on supported models.",
    )
    watermark: bool | None = Field(
        default=None,
        description="Add a visible AI-generated watermark on supported models. Seedream defaults to enabled.",
    )

    frame_count: int | None = Field(
        default=None,
        ge=2,
        le=16,
        strict=True,
        description="Number of frames for animated image output. Omit to use the model default.",
    )
    frame_duration_ms: int | None = Field(
        default=None,
        ge=20,
        le=655350,
        strict=True,
        description="Delay per animation frame in milliseconds. GIF rounds the delay to the nearest 10 milliseconds.",
    )

    complexity: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description="Planning effort before rendering. Omit to use the model default.",
    )
    quality: Literal["auto", "low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description="Rendering quality. Supported values depend on the model. Omit to keep its default.",
    )
    background: Literal["auto", "opaque", "transparent"] | None = Field(
        default=None,
        description="Background appearance. Transparent output requires PNG or WebP.",
    )
    output_format: Literal["png", "jpeg", "webp", "svg", "gif"] = Field(
        default="png", description="Format of the generated image file."
    )
    output_compression: int | None = Field(
        default=None,
        ge=0,
        le=100,
        strict=True,
        description="Compression setting from 0 to 100 for JPEG or WebP. Omit to use the model default.",
    )


class ImageConfig(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    resolution: str | None = Field(
        default=None,
        description="Resolution tier for automatic framing. Seedream accepts 1K, 1.5K or 2K; omit to use its default, or source-adaptive sizing for layers.",
    )

    size_mode: Literal["explicit", "auto"] = Field(
        default="explicit",
        description="Use explicit dimensions or let a supported model choose the output size. Auto cannot be combined with width, height or aspect_ratio.",
    )

    height: int | None = Field(
        default=None,
        description="Output height in pixels. Required for explicit sizing; omit when size_mode is auto.",
    )
    width: int | None = Field(
        default=None,
        description="Output width in pixels.",
    )
    aspect_ratio: str | None = Field(
        default=None,
        description=(
            "Output aspect ratio. "
            "The default is 1:1 if omitted. "
            "The width of the output will be updated to match the height based on the aspect ratio, "
            "rounded up to the nearest integer. "
        ),
    )
    infer_steps: int | None = Field(
        default=None,
        description=(
            "Number of denoising / inference steps. Higher values trade more "
            "compute for potentially finer detail. This is a best-effort match: "
            "if the model does not support it the model default "
            "is used. "
        ),
    )
    guidance_scale: list[float] | None = Field(
        default=None,
        description=(
            "Classifier-free guidance scale(s). Controls how strongly the output "
            "adheres to the prompt: higher values follow the prompt more closely "
            "at the cost of diversity. If the model supports multiple guidance "
            "scales, these will be applied in a sequence (e.g. per stage or per "
            "denoising phase). This is a best-effort match: if the model does "
            "not support it, or does not support the number of scales provided, "
            "the model default is used. "
        ),
    )

    # Accept the legacy scalar shape from tasks stored before guidance_scale
    # became a list, so old rows keep loading after the schema change.
    @field_validator("guidance_scale", mode="before")
    @classmethod
    def _coerce_scalar_guidance_scale(cls, v: object) -> object:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return [float(v)]
        return v


class DialogueTurn(BaseModel):
    """One speaker turn in a T2D (text to dialogue) task."""

    model_config = _WIRE_MODEL_CONFIG

    voice_id: str = Field(description="Voice speaking this turn.")
    text: str = Field(description="What this speaker says.")


class MusicChunk(BaseModel):
    """One segment of a T2M composition plan (ElevenLabs music_v2)."""

    model_config = _WIRE_MODEL_CONFIG

    text: str = Field(
        default="",
        description="Sung or spoken text for this segment. Empty for instrumental.",
    )
    duration_ms: int = Field(description="Segment length in milliseconds.")
    positive_styles: list[str] | None = Field(
        default=None, description="Styles this segment should have."
    )
    negative_styles: list[str] | None = Field(
        default=None, description="Styles this segment should avoid."
    )
    context_adherence: str | None = Field(
        default=None,
        description=(
            "How closely this segment follows the surrounding ones: 'low', "
            "'medium', or 'high'. Omitted uses the model default."
        ),
    )


class CompositionPlan(BaseModel):
    """Segment-by-segment structure for a T2M task, in place of a prompt."""

    model_config = _WIRE_MODEL_CONFIG

    chunks: list[MusicChunk] = Field(description="Ordered segments of the track.")


class UpscaleConfig(BaseModel):
    """Knobs for the UPSCALE task type.

    Kept off ``ImageConfig`` / ``VideoConfig`` so the configs every other surface
    sends stay free of fields that are meaningless there. Those configs carry
    only output geometry - and for image upscale models the geometry is derived
    by the server from the source, never sent by the client, because it sets the
    per-megapixel charge.

    Which knobs a model accepts is declared per surface in the capability grid;
    sending one the selected engine does not declare is rejected at admission.
    """

    model_config = _WIRE_MODEL_CONFIG

    engine: str | None = Field(
        default=None,
        description=(
            "Engine variant within the selected model, e.g. 'proteus' or "
            "'redefine'. Omit to use the model's default engine. Call "
            "list_models for the engines a model exposes."
        ),
    )
    target_size: Literal["2K", "4K", "8K"] | None = Field(
        default=None,
        description="Native output tier for image upscaling. Each source keeps its own proportions. Use instead of factor on supported models.",
    )
    factor: int | None = Field(
        default=None,
        description=(
            "Image upscale models only. How much to scale each edge, e.g. 2 "
            "doubles width and height. The result is clamped to the model's "
            "maximum output edge and area, and the final dimensions are "
            "returned in the task's image_config."
        ),
    )
    params: dict[str, float | bool | str] | None = Field(
        default=None,
        description=(
            "Engine tuning parameters, by name. Only send what you want to "
            "change: Topaz auto-configures anything omitted, so passing a value "
            "replaces their tuning rather than confirming it. Which names an "
            "engine accepts, and their bounds, come from list_models."
        ),
    )


class OptimizerConfig(BaseModel):
    """Optimizer settings for the TRAINING task type.

    Which settings a model accepts, and their ranges, come from the model's
    capability grid and are checked at admission.
    """

    model_config = _WIRE_MODEL_CONFIG

    weight_decay: float | None = Field(
        default=None,
        ge=0,
        description="Optimizer weight decay. Omit to use the model default.",
    )
    lr_schedule: Literal["constant", "linear", "cosine"] | None = Field(
        default=None,
        description=(
            "How the learning rate changes over the run: held `constant`, or "
            "lowered on a `linear` or `cosine` curve. Omit to use the model default."
        ),
    )


class TrainConfig(BaseModel):
    """Trainer settings for the TRAINING task type.

    Kept off the media configs the way ``UpscaleConfig`` is: a training request
    carries no prompt and no output geometry. Allowed ranges come from the
    model's capability grid and are checked at admission.
    """

    model_config = _WIRE_MODEL_CONFIG

    dataset: str = Field(
        description=(
            "The dataset archive to train on, as the @input/<artifact_path> "
            "reference returned by the upload endpoint for a .zip file."
        )
    )
    steps: int = Field(description="Number of optimizer steps to train for.")
    learning_rate: float = Field(description="Optimizer learning rate.")
    rank: int | None = Field(
        default=None,
        le=128,
        description="LoRA rank. LORA mode only. Default is 16 if not set. The maximum depends on the model, up to 128.",
    )
    alpha: float | None = Field(
        default=None,
        description="LoRA alpha scaling. LORA mode only; omit to use the model default.",
    )
    trigger_word: str | None = Field(
        default=None,
        description="Token prepended to every training prompt, and later to prompts that should use the adapter.",
    )
    eval_ratio: float | None = Field(
        default=None,
        description=(
            "Fraction of the dataset (0 to 1, exclusive) held out to report a "
            "validation loss during training. Omit or 0 to train on every sample."
        ),
    )
    default_caption: str | None = Field(
        default=None,
        description="Instruction used for samples that carry no caption of their own.",
    )
    checkpoint_name: str | None = Field(
        default=None,
        description=(
            "Name for the resulting adapter, shared across your account. Omit to get "
            "`<user_id>/<task_id>`. Letters, digits, `.`, `_` and `-`, up to 64 characters."
        ),
    )
    optimizer_config: OptimizerConfig | None = Field(
        default=None,
        description="Optimizer settings. Omit to use the model defaults.",
    )
    lora_type: Literal["IC_LORA", "CHARACTER_LORA"] | None = Field(
        default=None,
        description=(
            "LORA mode only: the kind of adapter to train. 'CHARACTER_LORA' learns "
            "from single videos and images. 'IC_LORA' learns to turn a reference "
            "video into a target video, from `<id>_start` / `<id>_end` video pairs. "
            "Omit to pick it from the dataset; when set, the dataset has to match."
        ),
    )


class AudioEditRange(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    start_seconds: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Start time in seconds of the segment to replace, or the insertion point when equal to end_seconds.",
    )
    end_seconds: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="End time in seconds of the segment to replace, or the insertion point when equal to start_seconds.",
    )


class TranslationGlossaryEntry(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    source: str = Field(
        min_length=1, max_length=256, description="Term in the source language."
    )
    target: str = Field(
        min_length=1, max_length=256, description="Translation to use for this term."
    )


class AudioTranslationConfig(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    target_language: str = Field(
        description="Language code for the dubbed audio and target subtitles, such as es-ES."
    )
    glossaries: list[TranslationGlossaryEntry] | None = Field(
        default=None,
        description="Fixed translations for specific terms. Omit when supplying target subtitles in src_file_urls.",
    )
    dialogue_enhancement: Literal["off", "low", "medium", "high"] | None = Field(
        default=None,
        description="How much to enhance the dialogue. Omit to use the model default.",
    )


class AudioConfig(BaseModel):
    """Configuration for audio generation.

    Supported fields and defaults depend on the selected model and task type.
    Provide text or generation instructions in ``TaskInput.prompt``. For YuE2,
    use the prompt for musical style and ``lyrics`` for the words to sing.
    For T2D, provide spoken text in ``turns`` instead of the prompt.
    """

    model_config = _WIRE_MODEL_CONFIG

    lyrics: str | None = Field(
        default=None,
        description=(
            "T2M models that accept separate lyrics: the words to sing, with "
            "section labels such as [Verse] and [Chorus]. Required for YuE2; "
            "provide the musical style in TaskInput.prompt. Omit for models "
            "that do not support separate lyrics."
        ),
    )

    audio_edit: AudioEditRange | None = Field(
        default=None,
        description=(
            "AUDIO_EDIT only: time range in seconds to replace or insert speech in a single "
            "source recording. Set start_seconds equal to end_seconds to insert speech. "
            "Omit to continue one clip or join two clips."
        ),
    )

    voice_id: str | None = Field(
        default=None,
        description="T2S only: the voice to speak the prompt.",
    )
    turns: list[DialogueTurn] | None = Field(
        default=None,
        description=(
            "T2D only: ordered speaker turns. The prompt is unused for T2D - "
            "all spoken text lives here."
        ),
    )
    duration_secs: float | None = Field(
        default=None,
        description=(
            "T2SFX and T2M models that support a requested duration: target audio "
            "length in seconds. Accepted ranges and defaults depend on the model. "
            "Omit for YuE2, which generates variable-length audio and does not "
            "accept a requested duration. Not accepted for V2SFX, where the "
            "length follows the clip."
        ),
    )
    stability: float | None = Field(
        default=None,
        description=(
            "T2S and T2D: 0-1. Lower is more emotionally variable, higher is "
            "more consistent. eleven_v3 accepts only 0.0, 0.5, or 1.0. "
            "Omitted uses the model default."
        ),
    )
    speed: float | None = Field(
        default=None,
        description="Speaking rate multiplier for T2S, T2A and VIDEO_DUBBING. Omit to use the model default.",
    )
    volume: float | None = Field(
        default=None,
        description=(
            "Fish Audio Speech and Dialogue: relative volume adjustment from -20 to 20. "
            "Zero leaves the level unchanged. Positive values generally sound louder. "
            "For T2A and VIDEO_DUBBING, this is a multiplier, and 1.0 uses the model's standard level."
        ),
    )
    pitch: int | None = Field(
        default=None,
        description="Pitch shift in semitones for T2A and VIDEO_DUBBING. Zero leaves pitch unchanged.",
    )
    sample_rate: int | None = Field(
        default=None,
        description="Output audio sample rate in Hz. Supported rates depend on the model and output format.",
    )
    translation: AudioTranslationConfig | None = Field(
        default=None,
        description="Target language and optional translation controls. Required for VIDEO_TRANSLATION.",
    )
    temperature: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Fish Audio Speech and Dialogue: controls expressiveness from 0 to 1. "
            "Higher values produce more variation. Lower values produce more consistent speech."
        ),
    )
    top_p: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Fish Audio Speech and Dialogue: controls diversity through nucleus sampling. "
            "Accepted range is 0.01 to 1. Lower values narrow the set of likely choices."
        ),
    )
    repetition_penalty: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "Fish Audio Speech and Dialogue: controls how strongly the model avoids repeating "
            "audio patterns. Accepted range is 0 to 2. Values above 1 reduce repetition."
        ),
    )
    similarity_boost: float | None = Field(
        default=None,
        description=(
            "T2S and T2D models that support similarity: 0-1. How closely the "
            "output tracks the original voice. "
            "Omitted uses the model default."
        ),
    )
    style: float | None = Field(
        default=None,
        description=(
            "T2S only: 0-1. Style exaggeration. Higher values cost more latency. "
            "Omitted uses the model default."
        ),
    )
    use_speaker_boost: bool | None = Field(
        default=None,
        description="T2S only: boost similarity to the original speaker.",
    )
    output_format: str | None = Field(
        default=None,
        description=(
            "Audio encoding; supported values and defaults depend on the model. "
            "YuE2 supports only `flac`, which is also its default, and produces "
            "a `.flac` file. ElevenLabs T2S, T2D and T2SFX support "
            "`mp3_22050_32`, `mp3_24000_48`, `mp3_44100_32`, `mp3_44100_64`, "
            "`mp3_44100_96`, `mp3_44100_128`, `mp3_44100_192`, "
            "`opus_48000_32`, `opus_48000_64`, `opus_48000_96`, "
            "`opus_48000_128` and `opus_48000_192`. ElevenLabs T2M also supports "
            "`mp3_48000_128`, `mp3_48000_192`, `mp3_48000_240` and "
            "`mp3_48000_320`. ElevenLabs defaults to `mp3_44100_128`. "
            "Mirelo T2SFX supports `wav`, `flac`, `mp3_128`, `mp3_192`, "
            "`mp3_256` and `mp3_320`, all 48 kHz mono, and defaults to `wav`. "
            "MP3 is stored as `.mp3`, Opus as `.ogg`, WAV as `.wav` and FLAC "
            "as `.flac`. The model list shows each model's `output_formats` "
            "and `default_output_format`."
        ),
    )
    apply_text_normalization: str | None = Field(
        default=None,
        description=(
            "T2S and T2D: 'auto' (default), 'on', or 'off'. Controls whether "
            "numbers, dates, and abbreviations are spelled out before synthesis."
        ),
    )
    normalization_language: str | None = Field(
        default=None,
        min_length=1,
        max_length=35,
        pattern=r"^[A-Za-z0-9_-]+$",
        description=(
            "Fish Audio Speech and Dialogue: language used to read numbers, dates, units, "
            "and symbols aloud, such as en-US or zh-CN. If omitted, Fish Audio detects the language "
            "from the text. This field is ignored when text normalization is off."
        ),
    )
    prompt_influence: float | None = Field(
        default=None,
        description=(
            "T2SFX models that support prompt influence, such as "
            "Eleven-SFX-v2: 0-1. How literally the sound follows the prompt. "
            "Omitted uses the model default."
        ),
    )
    loop: bool | None = Field(
        default=None,
        description=(
            "T2SFX models that support looping, such as Eleven-SFX-v2: "
            "generate a seamlessly looping clip."
        ),
    )
    force_instrumental: bool | None = Field(
        default=None,
        description="T2M only: generate without vocals.",
    )
    score: str | None = Field(
        default=None,
        description=(
            "T2M models that accept sheet music: a score for the song to "
            "follow, as uncompressed MusicXML or ABC in the model's own "
            "format. Vocal songs still need lyrics. The size limit depends on "
            "the model. Omit to let the model write the music."
        ),
    )
    composition_plan: CompositionPlan | None = Field(
        default=None,
        description=(
            "T2M only: build the track segment by segment instead of from a "
            "prompt. Mutually exclusive with `prompt`, and the track length is "
            "the sum of the segment durations rather than `duration_secs`."
        ),
    )


class TaskUpdate(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    status: TaskStatus
    progress: float | None = None


class ReferenceOrderItem(BaseModel):
    """One entry in the original cross-media R2V conditioning sequence.

    ``index`` addresses the matching ``src_*_urls`` list. Keeping order
    separate avoids duplicating URLs while preserving the sequence expected by
    models such as MiniMax H3.
    """

    model_config = _WIRE_MODEL_CONFIG

    type: Literal["image", "video", "audio"]
    index: int = Field(ge=0)


class SourceKeyframe(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    timestamp_secs: float = Field(ge=0, allow_inf_nan=False)
    note: str | None = Field(default=None, max_length=500)
    bounding_box: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def validate_box(self):
        if self.bounding_box is not None:
            left, top, right, bottom = self.bounding_box
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError(
                    "Bounding box must be ordered and normalized to [0, 1]"
                )
        return self

    def frame_at(self, fps: Fraction | int) -> int:
        return int(self.timestamp_secs * fps + 1e-8)


class EditConfig(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    scope: Literal["person", "head", "clothing", "object", "background"]
    target: str | None = Field(default=None, min_length=1, max_length=500)


class TaskInput(BaseModel):
    """
    Public input model for :meth:`machgen.client.MachGenClient.submit_task`.

    Model/task_type need to match the supported model list.
    """

    model_config = _WIRE_MODEL_CONFIG

    _layer_prompt_default = model_validator(mode="before")(_default_layer_prompt)

    @model_validator(mode="after")
    def _video_length(self) -> TaskInput:
        check_video_length(self.task_type, self.video_config)
        return self

    # What to generate
    model: str = Field(description="Model id, e.g. 'MiniMax-H3', 'Kling-v3'.")
    task_type: str = Field(
        description=(
            "one of:\n"
            "**T2I**, **I2I** (image), **T2V**, **I2V**, **R2V** (video), "
            "**UPSCALE** (image or video based on input type), "
            "**SHARPEN** (video), "
            "**T2S**, **T2D**, **T2SFX**, **V2SFX**, **T2M** (audio)"
        )
    )

    # Prompt
    prompt: str = Field(
        description=(
            "Text prompt driving generation. Unused for T2D, whose text lives "
            "in audio_config.turns."
        )
    )
    enhance_prompt: bool | None = Field(
        default=None,
        description=(
            "Enhance the prompt to get expected output. "
            "Most users should leave this in default setting. "
            "For new generation of models (LTX, MiniMax-H3 and beyond), "
            "turning off prompt enhancement would severely degrade quality. "
            "One should only disable for debugging purpose or advanced use cases. "
        ),
    )
    prompt_enhancement_level: Literal["DEFAULT", "FAST", "BALANCED", "DEEP"] | None = (
        None
    )
    prompt_enhancer: str | None = Field(
        default=None,
        description=(
            "What prompt enhancer to use.\n"
            "Options are: default, native. If not specified, the default will be used.\n\n"
            "**default**: use MachGen fine-tuned prompt enhancer for faster, quality output\n"
            "**native**: the original enhancer paired with the model "
            "(This is slower and should only be used if the default one shows issues.)\n\n"
            "If the model does not have one, this option will fallback to the default."
        ),
    )
    draft: bool | None = Field(
        default=None,
        description="Set to true with video_config.height=480 to generate a draft on supported video models.",
    )
    draft_source_task_id: str | None = Field(
        default=None,
        description=(
            "MachGen task ID of your completed draft. Use the same model and omit draft "
            "to render a separately billed 1080p final with the draft's settings."
        ),
    )
    # Output configuration
    video_config: VideoConfig | None = Field(
        default=None, description="Required for video task types."
    )
    safety_identifier: str | None = Field(
        default=None,
        max_length=128,
        description="Stable identifier for safety monitoring. Use a pseudonymous value rather than personal information. Supported by models with safety identifier controls. Seedream accepts up to 64 ASCII characters and stores and echoes the value on the platform; upstream forwarding is not guaranteed.",
    )
    search: SearchOptions | None = Field(
        default=None,
        description="Allow web search, image search or both. The model decides whether to search. Omit to disable search.",
    )
    image_output: ImageOutputOptions | None = Field(
        default=None,
        description="Optional image rendering controls. Check the model's supported options before submitting.",
    )
    image_config: ImageConfig | None = Field(
        default=None, description="Required for image task types."
    )
    audio_config: AudioConfig | None = Field(
        default=None, description="Required for audio tasks and VIDEO_TRANSLATION."
    )
    upscale_config: UpscaleConfig | None = Field(
        default=None,
        description=("Engine and tuning knobs for UPSCALE."),
    )
    edit_config: EditConfig | None = None
    mode: str | None = Field(
        default=None,
        description=(
            "TRAINING only: what to produce. 'LORA' trains an adapter over the "
            "frozen base model; 'FULL_MODEL' tunes every weight."
        ),
    )
    train_config: TrainConfig | None = Field(
        default=None, description="Required for the TRAINING task type."
    )
    seed: int | None = Field(
        default=None,
        description="Seed for reproducible generation. If not specified, a random seed will be used.",
    )
    priority: int | None = Field(
        default=None,
        ge=0,
        le=1,
        strict=True,
        description=(
            "Processing priority. 0 (default) is standard. 1 processes the task "
            "ahead of standard tasks at 1.5x the standard price and requires "
            "priority access on your account."
        ),
    )
    optimization_level: str | None = Field(
        default=None,
        description=(
            "Speed/quality trade-off tier: 'STANDARD/FAST/EXPRESS'. "
            "Higher optimization level means more aggressive optimizations, "
            "while lower level means more quality details. When not set, "
            "default levels are automatically applied.\n\n"
            "For GPT Image 2 (T2I and I2I), 'STANDARD' uses high image quality "
            "(default), and 'EXPRESS' uses low image quality."
        ),
    )

    adapter: str | None = Field(
        default=None,
        description=(
            "LoRA selector for the model, if supported. "
            "Omit to use the model's default.\n\n"
            "Currently supported on `MiniMax-H3-Turbo` (T2V, I2V, R2V):\n"
            "`larryvrh_v4_step600_ema` - 6 steps.\n"
            "`lightx2v_fl2v_8step_v10_native` - 8 steps.\n"
            "`silveroxides_dareties_fro099_v2` - 6 steps.\n"
            "`plaguekind_parasyte_turbo` - 6 steps.\n"
            "`silveroxides_4to8_dareties_v2` - 6 steps.\n"
            "`hyperflow` - 8 steps.\n"
            "`pika_h3_flex` - 6 steps."
        ),
    )

    # Source media (I2I, I2V, R2V)
    src_image_urls: list[str] | None = Field(
        default=None,
        description=(
            "Source / reference image URLs. "
            "For I2V, entry 0 is the start frame and an optional entry 1 is the end frame. "
            "For R2V, these are used as references, and `subject_to_image_ids` must be used "
            "if any @ handles are used in the prompt as references to the subjects. "
            "Public image URLs or base64 encoded data URLs can be used. "
        ),
    )
    keyframe_indices: list[Literal[0, -1]] | None = Field(
        default=None,
        description=(
            "I2V only: where each src_image_urls entry sits in the output, "
            "aligned 1:1 with that list. 0 is the first frame and -1 the last "
            "frame, so [0], [0, -1] and [-1] are the accepted values. Omitted "
            "keeps the positional reading (entry 0 first, entry 1 last). "
            "[-1] alone animates towards a single end frame and is honored only "
            "by models that support end-only input, including MiniMax-H3."
        ),
    )
    src_video_urls: list[str] | None = Field(
        default=None,
        description=(
            "Reference video URLs. Public http(s) URLs only. "
            "For V2SFX, the single clip to score."
        ),
    )
    src_audio_urls: list[str] | None = Field(
        default=None,
        description=(
            "Reference audio URLs for R2V surfaces that declare audio-reference "
            "support. Limits and whether audio may be sent alone are "
            "model-specific and enforced by the synced capability contract."
        ),
    )
    src_task_ids: list[str] | None = Field(
        default=None,
        description=(
            "The output artifact (video, image or trained weights) generated from the upstream task(s) "
            "will be used as the input together with its input unless overridden in this task. "
            "For most tasks (UPSCALE etc.), this should be a singleton list only. "
            "For TRAINING, the new training starts from the weights of the upstream training's last checkpoint, "
            "with a fresh optimizer. "
            "Invalid input will be rejected. "
        ),
    )
    src_file_urls: list[str] | None = Field(
        default=None,
        description=(
            "Public HTTPS document URLs or local paths for I2I or R2V surfaces "
            "that declare file input support. This mode may be mutually "
            "exclusive with ordinary media references on a given model. Local "
            "paths are uploaded by the Python client before submission."
        ),
    )
    src_webpage_urls: list[str] | None = Field(
        default=None,
        description=(
            "Public HTTPS pages on supported R2V surfaces, or a public YouTube video on supported I2I surfaces. "
            "This mode may be mutually exclusive with files and ordinary media "
            "references on a given model."
        ),
    )
    reference_video_operation: Literal["auto", "reference", "edit", "extend"] | None = (
        Field(
            default=None,
            description=(
                "How the primary reference video is used on R2V surfaces that "
                "declare these operations. 'reference' conditions a new video, "
                "'edit' modifies the primary clip while matching its framing and "
                "length, and 'extend' continues it with a requested output length. "
                "The primary clip is src_video_urls[0]. Omitted preserves legacy "
                "provider-classified behavior."
            ),
        )
    )
    reference_video_start_secs: list[float] | None = Field(
        default=None,
        description=(
            "R2V only: where each reference video starts being read, in seconds "
            "from the beginning of the clip, aligned 1:1 with src_video_urls as "
            "it stands after src_task_ids routing. Each value is >= 0 and must "
            "fall inside the clip; the remaining length is what the model sees "
            "and what is billed. Omitted reads every clip from 0. A non-zero "
            "start is honored only by models that declare it (MiniMax-H3)."
        ),
    )

    # Named references the prompt addresses via @name (R2V)
    subject_to_image_ids: dict[str, list[int]] | None = Field(
        default=None,
        description=(
            "R2V only: maps a subject name to the indices of its reference "
            "images in src_image_urls, e.g. {'alice': [0, 1], 'bob': [2]}. The "
            "prompt may address a subject via '@name'. Honored by vendors with "
            "named subjects (Vidu reference2video)."
        ),
    )
    subject_to_video_ids: dict[str, list[int]] | None = Field(
        default=None,
        description=(
            "R2V only: subject_to_image_ids for src_video_urls. A name may "
            "appear in only one of the three subject maps. Seedance 2.0 family only."
        ),
    )
    subject_to_audio_ids: dict[str, list[int]] | None = Field(
        default=None,
        description=(
            "R2V only: subject_to_image_ids for src_audio_urls. A name may "
            "appear in only one of the three subject maps. Seedance 2.0 family only."
        ),
    )
    reference_order: list[ReferenceOrderItem] | None = Field(
        default=None,
        description=(
            "R2V only: original order across image, video, and audio "
            "references. Each entry points to the matching src_*_urls list."
        ),
    )
    src_mask_url: str | None = Field(
        default=None,
        description="Optional PNG edit mask matching the first reference image. Transparent areas identify the region to edit. Supported only by models that accept masks.",
    )
    src_markup_url: str | None = Field(
        default=None,
        description="Optional transparent PNG annotation layer matching the first reference image after orientation. Keep the original image separate. Cannot be combined with an edit mask. Supported only by models that accept markup.",
    )
    continuation_task_id: str | None = Field(
        default=None,
        description="Optional completed task ID to continue editing, extending, or upscaling with its prior provider context. The task must belong to you and use the same model. For video editing or extension, explicitly set reference_video_operation to edit or extend. For UPSCALE, use this field to reuse provider context without resending the video; use src_task_ids to submit the completed video as a new input instead. Supported only by models and operations that accept continuation.",
    )
    media_resolutions: MediaResolutions | None = Field(
        default=None,
        description="Override input detail per reference on supported image edits. Omit for continuation edits.",
    )
    media_resolution: Literal["low", "medium", "high", "ultra_high"] | None = Field(
        default=None,
        description=(
            "Controls how much visual detail the model extracts from reference "
            "images and videos. Choose low, medium or high where supported. "
            "The ultra_high level is available only for image inputs on supported models. "
            "Higher detail uses more input tokens. Omit to use the model default."
        ),
    )
    # Policy
    moderate: bool = Field(
        default=True,
        description="Whether this request is screened by content moderation.",
    )

    # Delivery
    webhook_url: str | None = Field(
        default=None,
        description=(
            "Async generate only: https URL on a public host that receives the "
            "task's final status as one POST, using the same JSON as GET /tasks/{id} "
            "with the task id in the X-Task-Id header. Fires on every terminal state, "
            "including failure. Delivery is best-effort if the endpoint returns "
            "errors (non-2xx HTTP code). Redirects and "
            "private addresses are not followed. Delivery status for each "
            "webhook is shown under Webhooks on your profile page."
        ),
    )
    project_ids: list[str] | None = Field(
        default=None,
        max_length=100,
        description=(
            "Optional project ids to specify which projects this request belongs to. "
            "A request can be placed into multiple projects if needed."
        ),
    )
