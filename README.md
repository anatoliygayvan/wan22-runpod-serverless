# Wan 2.2 I2V 14B Custom LoRA — RunPod Serverless

Exact port of `traderharikrishna/Wan_2.2_I2V_14B_Custom_Lora` to **RunPod Serverless** (without Gradio/`spaces`).

## Features Preserved
- Base model: `thornmaze/WAMU_v3_WAN2.2_I2V_LIGHTNING`
- Quantization: `torchao` Int8 (`text_encoder`) + FP8 (`transformer`, `transformer_2`)
- Custom LoRA loading: `lora_loader.py` (`high_tr` / `low_tr` + independent scales)
- Frame interpolation: `RIFEv4.26_0921` (`frame_multiplier`: `16`, `32`, `64`, etc.)
- All 7 schedulers (`UniPCMultistep`, `FlowMatchEulerDiscrete`, `SASolver`, etc.)

## RunPod Serverless Setup
1. **GPU**: 48GB+ VRAM recommended (**L40S**, **A6000**, **A100 80GB**, or **H100**).
2. **Container Disk / Network Volume**: >= 50 GB (weights are cached in `/runpod-volume/huggingface`).
3. **Deploy**:
   - Push this folder to a GitHub repo and connect it in **RunPod -> Serverless -> New Endpoint -> GitHub Repo**, OR build & push the `Dockerfile` to Docker Hub.

## Example Request Payload
```json
{
  "input": {
    "input_image": "https://example.com/image.jpg",
    "prompt": "make this image come alive, cinematic motion, smooth animation",
    "steps": 4,
    "duration_seconds": 5.0,
    "scheduler": "UniPCMultistep",
    "flow_shift": 6.0,
    "frame_multiplier": 32,
    "loras": [
      {
        "repo": "owner/lora-repo",
        "file_high": "high_noise.safetensors",
        "file_low": "low_noise.safetensors",
        "high_scale": 1.0,
        "low_scale": 1.0
      }
    ]
  }
}
```
