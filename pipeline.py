import copy
import gc
import os
import random
import subprocess
import tempfile
import time
import uuid
import warnings

import numpy as np
import torch
from diffusers import (
    DEISMultistepScheduler,
    DPMSolverMultistepInverseScheduler,
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    FlowMatchEulerDiscreteScheduler,
    SASolverScheduler,
    UniPCMultistepScheduler,
)
from diffusers.pipelines.wan.pipeline_wan_i2v import WanImageToVideoPipeline
from diffusers.utils.export_utils import export_to_video
from PIL import Image
from torch.nn import functional as F
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    Int8WeightOnlyConfig,
    quantize_,
)

import lora_loader

os.environ["TOKENIZERS_PARALLELISM"] = "true"
warnings.filterwarnings("ignore")

MODEL_ID = os.getenv("WAN_MODEL_ID", "thornmaze/WAMU_v3_WAN2.2_I2V_LIGHTNING")

MAX_DIM = 832
MIN_DIM = 480
SQUARE_DIM = 640
MULTIPLE_OF = 16
MAX_SEED = np.iinfo(np.int32).max

FIXED_FPS = 16
MIN_FRAMES_MODEL = 8
MAX_FRAMES_MODEL = 321
MIN_DURATION = round(MIN_FRAMES_MODEL / FIXED_FPS, 1)
MAX_DURATION = round(MAX_FRAMES_MODEL / FIXED_FPS, 1)

SCHEDULER_MAP = {
    "FlowMatchEulerDiscrete": FlowMatchEulerDiscreteScheduler,
    "SASolver": SASolverScheduler,
    "DEISMultistep": DEISMultistepScheduler,
    "DPMSolverMultistepInverse": DPMSolverMultistepInverseScheduler,
    "UniPCMultistep": UniPCMultistepScheduler,
    "DPMSolverMultistep": DPMSolverMultistepScheduler,
    "DPMSolverSinglestep": DPMSolverSinglestepScheduler,
}

DEFAULT_PROMPT = "make this image come alive, cinematic motion, smooth animation"
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽, 过曝, 静态, 细节模糊不清, 字幕, 风格, 作品, 画作, 画面, 静止, "
    "整体发灰, 最差质量, 低质量, JPEG压缩残留, 丑陋的, 残缺的, 多余的手指, "
    "画得不好的手部, 画得不好的脸部, 畸形的, 毁容的, 形态畸形的肢体, 手指融合, "
    "静止不动的画面, 杂乱的背景, 三条腿, 背景人很多, 倒着走"
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ensure RIFE v4.26 is present
if not os.path.exists("train_log"):
    if not os.path.exists("RIFEv4.26_0921.zip"):
        print("Downloading RIFE v4.26 model...")
        subprocess.run(
            [
                "wget",
                "-q",
                "https://huggingface.co/thornmaze/RIFE/resolve/main/RIFEv4.26_0921.zip",
                "-O",
                "RIFEv4.26_0921.zip",
            ],
            check=True,
        )
    subprocess.run(["unzip", "-o", "RIFEv4.26_0921.zip"], check=True)

from train_log.RIFE_HDv3 import Model as RIFEModel  # noqa: E402

rife_model = RIFEModel()
rife_model.load_model("train_log", -1)
rife_model.eval()

def clear_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


print(f"Loading Wan 2.2 I2V 14B pipeline from {MODEL_ID} (CPU first for FP8/Int8 quantization)...")
pipe = WanImageToVideoPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
)
original_scheduler = copy.deepcopy(pipe.scheduler)

major, minor = torch.cuda.get_device_capability()
transformer_quant_cfg = (
    Float8DynamicActivationFloat8WeightConfig()
    if (major, minor) >= (8, 9)
    else Int8WeightOnlyConfig()
)
quant_label = "FP8" if (major, minor) >= (8, 9) else "Int8"
print(f"Quantizing components sequentially on CUDA SM {major}.{minor} -> CPU (Int8 text_encoder, {quant_label} transformers)...")
pipe.text_encoder.to("cuda")
quantize_(pipe.text_encoder, Int8WeightOnlyConfig())
pipe.text_encoder.to("cpu")
torch._dynamo.reset()
clear_vram()

pipe.transformer.to("cuda")
quantize_(pipe.transformer, transformer_quant_cfg)
pipe.transformer.to("cpu")
torch._dynamo.reset()
clear_vram()

pipe.transformer_2.to("cuda")
quantize_(pipe.transformer_2, transformer_quant_cfg)
pipe.transformer_2.to("cpu")
torch._dynamo.reset()
clear_vram()

pipe.enable_model_cpu_offload()
print("Pipeline ready (model CPU offload enabled).")


def get_num_frames(duration_seconds: float) -> int:
    frames = int(round(float(duration_seconds) * FIXED_FPS))
    frames = max(MIN_FRAMES_MODEL, min(MAX_FRAMES_MODEL, frames))
    # Wan expects 4k + 1 frames
    frames = ((frames - 1) // 4) * 4 + 1
    return max(MIN_FRAMES_MODEL, frames)


def resize_image(image: Image.Image) -> Image.Image:
    w, h = image.size
    if w == h:
        return image.resize((SQUARE_DIM, SQUARE_DIM), Image.LANCZOS)
    if w > h:
        new_w = MAX_DIM
        new_h = int(round(h * (MAX_DIM / w) / MULTIPLE_OF)) * MULTIPLE_OF
        new_h = max(MIN_DIM, min(MAX_DIM, new_h))
    else:
        new_h = MAX_DIM
        new_w = int(round(w * (MAX_DIM / h) / MULTIPLE_OF)) * MULTIPLE_OF
        new_w = max(MIN_DIM, min(MAX_DIM, new_w))
    return image.resize((new_w, new_h), Image.LANCZOS)


def resize_and_crop_to_match(image: Image.Image, target: Image.Image) -> Image.Image:
    tw, th = target.size
    w, h = image.size
    scale = max(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = image.resize((nw, nh), Image.LANCZOS)
    left = (nw - tw) // 2
    top = (nh - th) // 2
    return resized.crop((left, top, left + tw, top + th))


@torch.no_grad()
def interpolate_bits(frames_np, multiplier=2, scale=1.0):
    if isinstance(frames_np, list):
        T = len(frames_np)
        H, W, C = frames_np[0].shape
    else:
        T, H, W, C = frames_np.shape

    if multiplier < 2:
        if isinstance(frames_np, np.ndarray):
            return list(frames_np)
        return frames_np

    n_interp = multiplier - 1
    tmp = max(128, int(128 / scale))
    ph = ((H - 1) // tmp + 1) * tmp
    pw = ((W - 1) // tmp + 1) * tmp
    padding = (0, pw - W, 0, ph - H)

    def to_tensor(frame_np):
        t = torch.from_numpy(frame_np).to(device)
        t = t.permute(2, 0, 1).unsqueeze(0)
        return F.pad(t, padding).half()

    def from_tensor(tensor):
        t = tensor[0, :, :H, :W]
        t = t.permute(1, 2, 0)
        return t.float().cpu().numpy()

    def make_inference(I0, I1, n):
        if rife_model.version >= 3.9:
            return [rife_model.inference(I0, I1, (i + 1) * 1.0 / (n + 1), scale) for i in range(n)]
        middle = rife_model.inference(I0, I1, scale)
        if n == 1:
            return [middle]
        first_half = make_inference(I0, middle, n // 2)
        second_half = make_inference(middle, I1, n // 2)
        if n % 2:
            return [*first_half, middle, *second_half]
        return [*first_half, *second_half]

    out_frames = []
    I0 = to_tensor(frames_np[0])
    out_frames.append(from_tensor(I0))
    for i in range(1, T):
        I1 = to_tensor(frames_np[i])
        mids = make_inference(I0, I1, n_interp)
        for m in mids:
            out_frames.append(from_tensor(m))
        out_frames.append(from_tensor(I1))
        I0 = I1
    return out_frames


def run_generation(
    input_image: Image.Image,
    last_image: Image.Image | None = None,
    prompt: str = DEFAULT_PROMPT,
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT,
    steps: int = 4,
    duration_seconds: float = 5.0,
    guidance_scale: float = 1.0,
    guidance_scale_2: float = 1.0,
    seed: int = 42,
    randomize_seed: bool = False,
    quality: int = 5,
    scheduler_name: str = "UniPCMultistep",
    flow_shift: float = 6.0,
    frame_multiplier: int = 16,
    lora_groups: list[dict] | None = None,
):
    wall_start = time.time()
    num_frames = get_num_frames(duration_seconds)
    current_seed = random.randint(0, MAX_SEED) if randomize_seed else int(seed)

    resized_image = resize_image(input_image.convert("RGB"))
    processed_last_image = (
        resize_and_crop_to_match(last_image.convert("RGB"), resized_image)
        if last_image is not None
        else None
    )

    scheduler_class = SCHEDULER_MAP.get(scheduler_name, UniPCMultistepScheduler)
    config = copy.deepcopy(original_scheduler.config)
    if scheduler_class == FlowMatchEulerDiscreteScheduler:
        config["shift"] = float(flow_shift)
    else:
        config["flow_shift"] = float(flow_shift)
    pipe.scheduler = scheduler_class.from_config(config)

    clear_vram()
    task_id = str(uuid.uuid4())[:8]

    lora_loaded = False
    if lora_groups:
        try:
            lora_loaded = lora_loader.load_lora_slots(pipe, lora_groups)
        except Exception as e:
            print(f"[{task_id}] LoRA warning: {e}")
            try:
                lora_loader.unload_lora(pipe)
            except Exception:
                pass

    result = pipe(
        image=resized_image,
        last_image=processed_last_image,
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=resized_image.height,
        width=resized_image.width,
        num_frames=num_frames,
        guidance_scale=float(guidance_scale),
        guidance_scale_2=float(guidance_scale_2),
        num_inference_steps=int(steps),
        generator=torch.Generator(device="cuda").manual_seed(current_seed),
        output_type="np",
    )

    if lora_loaded:
        lora_loader.unload_lora(pipe)

    raw_frames_np = result.frames[0]
    pipe.scheduler = original_scheduler

    frame_factor = max(1, int(frame_multiplier) // FIXED_FPS)
    if frame_factor > 1:
        rife_model.device()
        rife_model.flownet = rife_model.flownet.half()
        final_frames = interpolate_bits(raw_frames_np, multiplier=frame_factor)
    else:
        final_frames = list(raw_frames_np)

    final_fps = FIXED_FPS * frame_factor
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmpfile:
        video_path = tmpfile.name

    export_to_video(final_frames, video_path, fps=final_fps, quality=int(quality))
    elapsed = round(time.time() - wall_start, 2)

    return {
        "video_path": video_path,
        "seed": current_seed,
        "width": resized_image.width,
        "height": resized_image.height,
        "num_frames": len(final_frames),
        "fps": final_fps,
        "elapsed_sec": elapsed,
        "task_id": task_id,
    }
