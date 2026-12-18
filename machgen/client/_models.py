"""Wire-level response models shared between client and server.

The server ([frontend/api_server.py](frontend/api_server.py)) and the external
client both import these so the JSON schema stays in lock-step.

**Schema evolution policy.** Every model here sets ``extra="ignore"`` so an
older peer (client *or* server) silently drops fields it doesn't know about.
That means new fields can be added without coordinating a release across both
sides — but it requires:

- New fields are always **optional** (carry a default).
- Existing required fields are **never removed or renamed**.
- Enum members are **never removed** (additions are tolerated by the receiver
  only if the receiver doesn't dispatch on the enum value).

These rules are enforced by reviewer discipline, not by code; the test
[tests/api/test_wire_compat.py](tests/api/test_wire_compat.py) pins the
``extra="ignore"`` behavior so a regression flips a red light.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from machgen.client.api import ImageLayerMetadata, TaskStatus

_WIRE_MODEL_CONFIG = ConfigDict(extra="ignore")


class TaskMetadata(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    private_voice_id: str | None = Field(
        default=None,
        description="MachGen voice ID for the private Fish Audio voice used in this Speech task, when available.",
    )

    prompt: str = Field(description="Prompt the task was submitted with.")
    model_prompt: str | None = Field(
        default=None, description="Full server-materialized prompt used for generation."
    )
    prompt_expansion_elapsed_ms: int | None = Field(
        default=None,
        description="Time spent materializing the prompt, in milliseconds, when measured.",
    )
    prompt_enhancement_level: str | None = None
    high_motion: bool | None = None
    optimization_level: str | None = None
    optimization_level_adjusted_from: str | None = None
    model: str | None = Field(default=None, description="Resolved model id.")
    task_type: str | None = Field(default=None, description="Resolved task type.")
    seed: int | None = Field(default=None, description="Seed used for generation.")
    fps: int | None = Field(default=None, description="Frames per second (video).")
    height: int | None = Field(default=None, description="Output height in pixels.")
    width: int | None = Field(default=None, description="Output width in pixels.")
    aspect_ratio: str | None = Field(default=None, description="Output aspect ratio.")
    resolution_label: str | None = Field(
        default=None,
        description="Display-safe resolution, such as 1K · 16:9 or 1280x720.",
    )
    duration_secs: float | None = Field(
        default=None,
        description=(
            "Clip duration in seconds (video/audio), including fractional seconds. "
            "For trimmed videos, this is the delivered duration, excluding "
            "generation padding; it does not change generation billing."
        ),
    )
    num_frames: int | None = Field(
        default=None,
        description=(
            "Delivered video frame count for frame-count tasks. Trimmed videos "
            "exclude generation padding. The final frame can be shorter than "
            "1/fps, so use duration_secs for the exact clip length."
        ),
    )
    src_image_urls: list[str] | None = Field(
        default=None, description="Source / reference image refs."
    )
    input_video_secs: float | None = Field(
        default=None, description="Total reference-video seconds used for billing."
    )
    src_video_urls: list[str] | None = Field(
        default=None, description="Source / reference video refs."
    )
    src_audio_urls: list[str] | None = Field(
        default=None, description="Source / reference audio refs."
    )
    src_file_urls: list[str] | None = Field(
        default=None, description="Source file refs."
    )
    src_webpage_urls: list[str] | None = Field(
        default=None, description="Source webpage URLs."
    )
    acceleration: str | None = Field(
        default=None, description="Acceleration profile applied by the backend."
    )
    adapter: str | None = Field(
        default=None, description="LoRA selector the task was submitted with."
    )
    draft: bool | None = Field(
        default=None,
        description="True when the output is a 480p draft video.",
    )
    draft_expires_at_ms: int | None = Field(
        default=None,
        description="Deadline for rendering a final video from this draft, in Unix milliseconds.",
    )
    draft_source_task_id: str | None = Field(
        default=None,
        description="MachGen task ID of the draft used to render this final video.",
    )


class TaskOutputType(StrEnum):
    """A task may have 1 or more types of output."""

    TEXT = "text"
    VIDEO = "video"
    IMAGE = "image"
    AUDIO = "audio"


class ModerationStage(StrEnum):
    INPUT = "input"
    OUTPUT = "output"


class ModerationResult(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    flagged: bool = Field(
        default=False, description="Whether moderation matched a block category."
    )
    stage: ModerationStage | None = Field(
        default=None, description="Which stage flagged (input or output)."
    )
    surface: str | None = Field(
        default=None, description='Surface that tripped: "text" or "image".'
    )
    categories: list[str] = Field(
        default_factory=list, description="Matched block categories."
    )
    source: str | None = Field(
        default=None,
        description='Who produced the verdict: "machgen" (OpenAI) or "vendor".',
    )
    moderation_time_secs: float | None = Field(
        default=None, description="Wall-clock time spent in the moderation call(s)."
    )


class OutputImage(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    url: str = Field(description="Authenticated asset URL for this result image.")
    width: int = Field(gt=0, description="Delivered width in pixels.")
    height: int = Field(gt=0, description="Delivered height in pixels.")
    output_format: Literal["png", "jpeg", "webp", "gif", "svg"] = Field(
        description="Inspected file format."
    )
    background: Literal["transparent", "opaque"] | None = Field(
        default=None,
        description="Whether raster pixels contain any transparency; omitted when not inspected.",
    )
    layer: ImageLayerMetadata | None = Field(
        default=None, description="Layer placement and optional recognized text."
    )


class OutputFileMetadata(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    kind: Literal["audio", "subtitle"] = Field(description="Media type of the file.")
    role: Literal["stem", "dubbed_audio", "source_subtitles", "target_subtitles"] = (
        Field(
            description="Identifies a separated track, dubbed audio, or the language of the subtitle file."
        )
    )
    format: str = Field(description="File format, such as mp3, wav or srt.")
    duration_secs: float | None = Field(
        default=None, description="Audio duration in seconds, when available."
    )
    stem_type: str | None = Field(
        default=None,
        description="Category of a separated track, such as speaker, sfx, bgm or composite.",
    )
    description: str | None = Field(
        default=None, description="Model-provided description of a separated track."
    )


class OutputFile(OutputFileMetadata):
    url: str = Field(
        description="MachGen file URL. Use the same authentication as for task status."
    )


class ImageCitation(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    image_index: int = Field(
        description="Zero-based index of the generated image this source supports."
    )
    url: str = Field(
        description="External source page. Link directly to this page for attribution."
    )
    title: str | None = Field(
        default=None, description="Title of the source page, when available."
    )
    image_url: str | None = Field(
        default=None,
        description="External reference image. If shown, link it directly to the source page.",
    )


class ImageGrounding(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    web_queries: list[str] = Field(
        default_factory=list, description="Web search queries reported for this task."
    )
    image_queries: list[str] = Field(
        default_factory=list, description="Image search queries reported for this task."
    )
    sources: list[ImageCitation] = Field(
        default_factory=list,
        description="Source pages associated with the delivered images.",
    )


class TextPart(BaseModel):
    type: Literal["text"]
    text: str = Field(
        description="Visible text. Preserve whitespace between adjacent parts."
    )


class ImagePart(BaseModel):
    type: Literal["image"]
    image_index: int = Field(
        ge=0,
        description="Zero-based index in output_images, or zero for the single primary image.",
    )


class GenerateResponse(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    task_ids: list[str] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Ordered task IDs returned when submitting n > 1 independent images. task_id is the first ID. Poll each task separately.",
    )
    output_parts: list[TextPart | ImagePart] | None = Field(
        default=None,
        description="Visible text and image references in their original order when include_text is enabled.",
    )
    grounding: ImageGrounding | None = Field(
        default=None,
        description="Search queries and citations available after a search-enabled image task completes.",
    )
    thought_summaries: list[str] | None = Field(
        default=None,
        description="Optional reasoning summaries for the completed image task. May be empty even when requested.",
    )
    output_images: list[OutputImage] | None = Field(
        default=None,
        description="Completed image results in delivery order. For decomposition, index zero is the base image and subsequent entries are layers.",
    )
    output_files: list[OutputFile] | None = Field(
        default=None,
        description="Files in delivery order. Stem separation lists every track. Video translation lists dubbed audio and any available subtitles.",
    )
    usage: dict[str, Any] | None = Field(
        default=None,
        description="Image and token counts when available. Seedream usage is calculated from delivered images, with source=calculated; output_tokens and total_tokens equal total output pixels divided by 256, rounded down. This is not a provider-reported billing receipt.",
    )
    safety_identifier: str | None = Field(
        default=None,
        description="Echo of the request's pseudonymous end-user identifier. Seedream stores this on the platform; upstream forwarding is not guaranteed.",
    )

    task_id: str = Field(
        description="Server-assigned id; poll status and download the asset with it."
    )
    metadata: TaskMetadata = Field(
        description="Resolved task parameters and output metadata. Trimmed video lengths describe the delivered clip."
    )
    task_output: dict[TaskOutputType, str] | None = Field(
        default=None,
        description="Per output-type asset locators, as they become available.",
    )
    moderation: ModerationResult | None = Field(
        default=None,
        description="Set when moderation rejected the request at admission. The task was admitted then immediately failed (refunded); no generation work was done.",
    )


class TaskProgress(BaseModel):
    """Where a long-running task is, for task types that report it (TRAINING)."""

    model_config = _WIRE_MODEL_CONFIG

    step: int = Field(description="Steps completed so far.")
    total_steps: int = Field(description="Steps the task will run in total.")
    elapsed_secs: float | None = Field(
        default=None, description="Seconds spent training so far."
    )


class ImagePreview(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    id: str = Field(description="Unique preview identifier within the task.")
    partial_image_index: int = Field(
        description="Zero-based preview index within the current attempt."
    )
    url: str = Field(description="Authenticated URL for this intermediate image.")
    output_format: str = Field(description="File format of the preview.")


class TaskStatusResponse(GenerateResponse):
    image_previews: list[ImagePreview] = Field(
        default_factory=list,
        description="Intermediate images available while a supported image task renders. These are previews, not completed outputs.",
    )
    status: TaskStatus = Field(description="Current task status.")
    created_at: datetime | None = Field(
        default=None, description="When the task was created, in UTC."
    )
    completed_at: datetime | None = Field(
        default=None, description="When the task ended, completed or failed, in UTC."
    )
    code: str | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
        description="Failure code for a failed task.",
    )
    error_msg: str | None = Field(
        default=None, description="Failure reason, set when status is FAILED."
    )
    generation_time_secs: float | None = Field(
        default=None,
        description="The executor's measured generation duration once COMPLETED.",
    )
    active_generation_time_secs: float | None = Field(
        default=None,
        description=(
            "Current wall-clock elapsed duration for the active RUNNING attempt; "
            "unset outside RUNNING."
        ),
    )
    upload_time_secs: float | None = Field(
        default=None, description="Time spent uploading the asset after generation."
    )
    queue_time_secs: float | None = Field(
        default=None,
        description=(
            "Current queue elapsed time while PENDING; the final queue wait "
            "through the control-plane trial insert after generation begins."
        ),
    )
    moderation: ModerationResult | None = Field(
        default=None,
        description="Structured moderation verdict when the task failed or was blocked by moderation.",
    )
    execution_provider: str | None = Field(
        default=None,
        description=(
            'Who ran the execution - "machgen" whenever any stage of the task '
            'ran on MachGen GPUs, otherwise "partner".'
        ),
    )
    overflow_converted: bool = Field(
        default=False,
        description=(
            "Whether long queuing moved this task off self-hosted capacity to "
            "an on-demand provider. Readable before the task finishes."
        ),
    )
    progress: TaskProgress | None = Field(
        default=None,
        description=(
            "Step progress while a TRAINING task is RUNNING; unset for task "
            "types that do not report it."
        ),
    )
    live_config: dict[str, Any] | None = Field(
        default=None, description="Livestream related configs, if applicable"
    )


class UploadResponse(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    artifact_path: str = Field(
        description="Storage path of the uploaded input; reference it as @input/<artifact_path>."
    )
    duration_secs: float | None = Field(
        default=None,
        description="Exact source duration in seconds, when available for audio or video uploads.",
    )
    fps: float | None = Field(
        default=None, description="Source frame rate. Video uploads only."
    )
    frame_count: int | None = Field(
        default=None,
        description=(
            "Exact source frame count, sent to upscaling providers that rebuild "
            "the source container. Video uploads only."
        ),
    )


class TaskBillingResponse(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    task_id: str = Field(description="ID of the task.")
    generation_cost_micros: int = Field(
        description="The cost for this generation (in microdollars).",
    )
    generation_credit_micros: int = Field(
        description="The credit returned for this generation (in microdollars).",
    )
    net_cost_micros: int = Field(
        description="Cost minus Generation Credit, in microdollars. The amount this task actually cost you.",
    )


class AccountResponse(BaseModel):
    model_config = _WIRE_MODEL_CONFIG

    account_id: str = Field(description="ID of this account")
    balance_micros: int = Field(
        description=(
            "Balance of this account (in microdollars). "
            "On a postpaid account this is the credit remaining."
        )
    )
    autoreload_enabled: bool = Field(
        default=False, description="If auto-reload is enabled on this account"
    )
    pending_tasks: int | None = Field(
        default=None,
        description="Current number of scheduled but not running tasks under this account",
    )
    running_tasks: int | None = Field(
        default=None, description="Current number of running tasks under this account"
    )
