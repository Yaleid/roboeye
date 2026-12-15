"""GPU 冒烟测试: torch+CUDA, CLIP, VLM 多图推理 + JSON 结构化输出。"""
import base64
import io
import json
import os
import sys
import time

MODEL = os.environ.get("SMOKE_VLM", "Qwen/Qwen2.5-VL-3B-Instruct")
SKIP_VLLM = os.environ.get("SMOKE_SKIP_VLLM") == "1"
SCHEMA = {
    "type": "object",
    "properties": {
        "color": {"type": "string", "enum": ["red", "green", "blue", "other"]},
        "lighting": {"type": "string", "enum": ["bright", "dim", "mixed"]},
    },
    "required": ["color", "lighting"],
}
QUESTION = ("Both images show the same scene. What color is the square, and is the scene "
            "bright or dim? Reply only with a JSON object with keys color and lighting.")


def make_image():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (448, 448), (20, 20, 20))
    ImageDraw.Draw(img).rectangle([150, 150, 300, 300], fill=(220, 30, 30))
    return img


def test_torch():
    import torch
    print("torch", torch.__version__, "| cuda build", torch.version.cuda,
          "| available", torch.cuda.is_available())
    assert torch.cuda.is_available(), "容器内看不到 GPU: 检查是否带了 --nv"
    free, total = torch.cuda.mem_get_info()
    print("gpu", torch.cuda.get_device_name(0), f"| free {free/2**30:.1f}/{total/2**30:.1f} GiB")
    x = torch.randn(4096, 4096, device="cuda")
    (x @ x).sum().item()
    print("[OK] torch matmul")


def test_clip(img):
    import open_clip
    import torch
    model, _, prep = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai",
                                                           device="cuda")
    tok = open_clip.get_tokenizer("ViT-L-14")
    with torch.no_grad():
        ie = model.encode_image(prep(img).unsqueeze(0).cuda())
        te = model.encode_text(tok(["a red square on a black background",
                                    "a photo of a dog"]).cuda())
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = te / te.norm(dim=-1, keepdim=True)
        probs = (100 * ie @ te.T).softmax(-1)[0].tolist()
    print("clip probs [red square, dog] =", [round(p, 3) for p in probs])
    assert probs[0] > probs[1], "CLIP 结果异常"
    del model
    torch.cuda.empty_cache()
    print("[OK] CLIP")


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def test_vllm(img):
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.6,
              limit_mm_per_prompt={"image": 4}, enforce_eager=True)
    print(f"vLLM load {time.time()-t0:.1f}s")
    try:
        from vllm.sampling_params import StructuredOutputsParams
        sp = SamplingParams(temperature=0, max_tokens=64,
                            structured_outputs=StructuredOutputsParams(json=SCHEMA))
        mode = "StructuredOutputsParams"
    except ImportError:
        try:
            from vllm.sampling_params import GuidedDecodingParams
            sp = SamplingParams(temperature=0, max_tokens=64,
                                guided_decoding=GuidedDecodingParams(json=SCHEMA))
            mode = "GuidedDecodingParams"
        except ImportError:
            sp = SamplingParams(temperature=0, max_tokens=64)
            mode = "none (prompt-only JSON)"
    print("structured output mode:", mode)
    url = data_url(img)
    msg = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": QUESTION}]}]
    t0 = time.time()
    outs = llm.chat([msg] * 8, sampling_params=sp)
    dt = time.time() - t0
    text = outs[0].outputs[0].text
    print("raw output:", text)
    ans = json.loads(text[text.find("{"):text.rfind("}") + 1])
    print("parsed:", ans, f"| 8 prompts in {dt:.2f}s ({dt/8:.2f}s each, 2 images per prompt)")
    assert ans["color"] == "red", "VLM 没认出红色"
    print("[OK] vLLM multi-image + JSON")


def test_hf(img):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    try:
        model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                            device_map="cuda")
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                                            device_map="cuda")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "image", "image": img},
                                         {"type": "text", "text": QUESTION}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt").to("cuda")
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    text = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    print("raw output:", text, f"| {time.time()-t0:.2f}s")
    assert "red" in text.lower(), "VLM 没认出红色"
    print("[OK] transformers multi-image")


def main():
    img = make_image()
    test_torch()
    test_clip(img)
    test_hf(img) if SKIP_VLLM else test_vllm(img)
    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print("RESULT: FAIL", type(e).__name__, e)
        raise
    sys.exit(0)
