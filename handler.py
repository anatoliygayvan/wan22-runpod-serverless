import base64
import io
import os
import urllib.request

import runpod
from PIL import Image

from pipeline import DEFAULT_NEGATIVE_PROMPT, DEFAULT_PROMPT, run_generation


def _decode_image(value: str) -> Image.Image:
    if value.startswith("http://") or value.startswith("https://"):
        req = urllib.request.Request(value, headers={"User-Agent": "Wan22-RunPod/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return Image.open(io.BytesIO(resp.read()))
    if "," in value and value.startswith("data:"):
        value = value.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(value)))


def handler(job: dict) -> dict:
    job_input = job.get("input", {})

    raw_image = job_input.get("input_image") or job_input.get("image")
    if not raw_image:
        return {"error": "Missing required field: input_image (base64 or URL)"}

    input_image = _decode_image(raw_image)
    raw_last = job_input.get("last_image")
    last_image = _decode_image(raw_last) if raw_last else None

    result = run_generation(
        input_image=input_image,
        last_image=last_image,
        prompt=job_input.get("prompt", DEFAULT_PROMPT),
        negative_prompt=job_input.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT),
        steps=int(job_input.get("steps", 4)),
        duration_seconds=float(job_input.get("duration_seconds", 5.0)),
        guidance_scale=float(job_input.get("guidance_scale", 1.0)),
        guidance_scale_2=float(job_input.get("guidance_scale_2", 1.0)),
        seed=int(job_input.get("seed", 42)),
        randomize_seed=bool(job_input.get("randomize_seed", False)),
        quality=int(job_input.get("quality", 5)),
        scheduler_name=job_input.get("scheduler", "UniPCMultistep"),
        flow_shift=float(job_input.get("flow_shift", 6.0)),
        frame_multiplier=int(job_input.get("frame_multiplier", 16)),
        lora_groups=job_input.get("loras") or job_input.get("lora_groups"),
    )

    video_path = result.pop("video_path")
    try:
        with open(video_path, "rb") as f:
            video_b64 = base64.b64encode(f.read()).decode("utf-8")
    finally:
        if os.path.exists(video_path):
            os.remove(video_path)

    result["video_base64"] = video_b64
    return result


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
