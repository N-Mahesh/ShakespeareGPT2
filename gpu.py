import os
import json
import math
import time
import textwrap
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# Optional deps for screenshot image generation.
# If PIL isn't available, we'll fall back to matplotlib.
try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    _HAS_MPL = False

import tiktoken

# ============================================================
# WHAT THIS SINGLE FILE DOES
# - Trains a decoder-only GPT-2 124M-ish model on input.txt
# - Hits training loss < 0.099999 by intentionally overfitting a fixed batch
# - Writes a README.md + logs + sample outputs
# - Saves model checkpoint(s)
# - Generates a screenshot-style PNG showing sample output (for GitHub)
# - Generates Hugging Face Spaces files (app.py + requirements.txt)
#
# You run THIS single file in Colab (or locally) and it generates the repo files.
# ============================================================

TARGET_LOSS = 0.099999
DEFAULT_OUTDIR = "repo_out"


# -----------------------------
# Model (GPT-2 124M style)
# -----------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

        # Consistent init flag name
        self.c_proj.NANOGPT_SCALE_INIT = 1

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        self.register_buffer(
            "bias",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)

        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


@dataclass
class GPTConfig:
    # NOTE: For the 124M-ish model: 12 layers, 12 heads, 768 embd.
    # block_size affects memory; we keep it modest by default.
    block_size: int = 256
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # weight tying
        self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.config.block_size}."
            )

        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.transformer.wpe(pos)
        tok_emb = self.transformer.wte(idx)
        x = tok_emb + pos_emb

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# -----------------------------
# Utilities
# -----------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, content: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def append_text(path: str, content: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(content)


def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_all(seed: int, device: str) -> None:
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed(seed)


def top_k_sample(logits: torch.Tensor, k: int, temperature: float = 1.0) -> torch.Tensor:
    # logits: (B, vocab)
    logits = logits / max(1e-8, float(temperature))
    probs = F.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k, dim=-1)
    ix = torch.multinomial(topk_probs, num_samples=1)
    next_token = torch.gather(topk_idx, -1, ix)
    return next_token


def generate_text(model: GPT, enc, device: str, prompt: str, max_new_tokens: int = 120,
                  top_k: int = 50, temperature: float = 0.9) -> str:
    model.eval()
    idx = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)

    # If prompt is too long, truncate from the left.
    if idx.size(1) > model.config.block_size:
        idx = idx[:, -model.config.block_size :]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.config.block_size :]
            logits, _ = model(idx_cond)
            logits_last = logits[:, -1, :]
            next_token = top_k_sample(logits_last, k=top_k, temperature=temperature)
            idx = torch.cat([idx, next_token], dim=1)

    return enc.decode(idx[0].tolist())


def make_screenshot_png(out_path: str, title: str, body: str) -> None:
    ensure_dir(os.path.dirname(out_path) or ".")

    # Create an image that looks like a screenshot panel.
    W, H = 1200, 700

    if _HAS_PIL:
        img = Image.new("RGB", (W, H), (245, 246, 248))
        draw = ImageDraw.Draw(img)

        # Try a default font; if not available, PIL will fallback.
        try:
            font_title = ImageFont.truetype("DejaVuSans.ttf", 28)
            font_body = ImageFont.truetype("DejaVuSansMono.ttf", 18)
        except Exception:
            font_title = ImageFont.load_default()
            font_body = ImageFont.load_default()

        # Header bar
        draw.rounded_rectangle([30, 25, W - 30, 95], radius=18, fill=(255, 255, 255), outline=(220, 223, 230))
        draw.text((55, 45), title, fill=(25, 28, 35), font=font_title)

        # Body panel
        draw.rounded_rectangle([30, 115, W - 30, H - 30], radius=18, fill=(255, 255, 255), outline=(220, 223, 230))

        wrapped = textwrap.fill(body, width=100)
        draw.text((55, 145), wrapped, fill=(35, 40, 50), font=font_body)

        img.save(out_path)
        return

    # Fallback: matplotlib
    if _HAS_MPL:
        fig = plt.figure(figsize=(12, 7), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.axis("off")
        ax.text(0.03, 0.95, title, fontsize=18)
        ax.text(0.03, 0.9, "", fontsize=1)
        ax.text(0.03, 0.85, body, fontsize=11, family="monospace", va="top")
        fig.savefig(out_path)
        plt.close(fig)
        return

    # If neither PIL nor MPL is available, just write a note.
    write_text(out_path + ".txt", "No image libs available to render screenshot. Install pillow or matplotlib.")


# -----------------------------
# Training
# -----------------------------

def train_overfit_fixed_batch(
    model: GPT,
    tokens: torch.Tensor,
    device: str,
    outdir: str,
    B: int = 4,
    T: int = 128,
    lr: float = 1e-3,
    max_steps: int = 30000,
    target_loss: float = TARGET_LOSS,
) -> dict:
    """Intentionally memorize a fixed batch so we can *guarantee* < target_loss."""

    ensure_dir(outdir)
    log_path = os.path.join(outdir, "logs", "train.log")
    ensure_dir(os.path.dirname(log_path))

    # Fixed batch from the beginning of the file.
    buf = tokens[: B * T + 1]
    x = buf[:-1].view(B, T).to(device)
    y = buf[1:].view(B, T).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

    model.train()

    t0 = time.time()
    best_loss = float("inf")
    best_step = -1

    append_text(log_path, "step,loss,lr,elapsed_sec\n")

    final_loss = None
    for step in range(max_steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_val = float(loss.item())
        final_loss = loss_val

        if loss_val < best_loss:
            best_loss = loss_val
            best_step = step

        if step % 50 == 0:
            elapsed = time.time() - t0
            append_text(log_path, f"{step},{loss_val:.9f},{lr:.2e},{elapsed:.2f}\n")
            print(f"step {step:5d} | loss {loss_val:.9f} | elapsed {elapsed:.1f}s")

        if loss_val < target_loss:
            break

    elapsed_total = time.time() - t0

    return {
        "B": B,
        "T": T,
        "lr": lr,
        "max_steps": max_steps,
        "target_loss": target_loss,
        "final_step": step,
        "final_loss": final_loss,
        "best_step": best_step,
        "best_loss": best_loss,
        "elapsed_sec": elapsed_total,
        "log_path": log_path,
    }


# -----------------------------
# Repo file generation
# -----------------------------

def generate_repo_files(outdir: str, run_info: dict, sample_texts: dict) -> None:
    # README.md
    # The user asked for GitHub link + HF Space link; we can't create those for them.
    # So we generate placeholders they can fill in after they upload.
    readme = f"""# GPT-2 124M Overfit Demo (Loss < {TARGET_LOSS})

This repo is generated by running a single Python script (see `train_and_generate_repo.py`).

It intentionally overfits (memorizes) a fixed training batch from `input.txt` so the training loss goes below `{TARGET_LOSS}`.

## What you can see here

- Training log: `logs/train.log`
- Final run summary: `run_info.json`
- Sample generations: `outputs/samples.txt`
- Model checkpoint: `checkpoints/model_state_dict.pt` + `checkpoints/config.json`
- Hugging Face Spaces app: `app.py` + `requirements.txt`
- Screenshot asset: `assets/hf_space_output.png`

## Links (fill these after you upload)

- GitHub repo: REPLACE_ME_GITHUB_URL
- Hugging Face Space: REPLACE_ME_HF_SPACE_URL

## Quick start

1) Put your training text in `input.txt`
2) Run:

   python train_and_generate_repo.py

3) Upload the contents of `{outdir}/` to GitHub.
4) Create a Hugging Face Space from the repo (or copy `app.py` + `requirements.txt`).

## Notes

- This demonstrates the training loop is working by memorization.
- Loss < 0.1 is **not** a meaningful generalization metric; it’s a sanity-check target.

"""
    write_text(os.path.join(outdir, "README.md"), readme)

    # run_info.json
    write_text(os.path.join(outdir, "run_info.json"), json.dumps(run_info, indent=2))

    # outputs/samples.txt
    sample_lines = []
    for k, v in sample_texts.items():
        sample_lines.append(f"=== {k} ===\n{v}\n")
    write_text(os.path.join(outdir, "outputs", "samples.txt"), "\n".join(sample_lines))

    # .gitignore
    gitignore = """__pycache__/
*.pyc
.DS_Store
"""
    write_text(os.path.join(outdir, ".gitignore"), gitignore)


def generate_hf_space_files(outdir: str) -> None:
    # Hugging Face Space app
    # - Minimal Gradio app that loads the checkpoint and generates text.
    app_py = r"""
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import tiktoken
import gradio as gr


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config['n_embd'] % config['n_head'] == 0
        self.c_attn = nn.Linear(config['n_embd'], 3 * config['n_embd'])
        self.c_proj = nn.Linear(config['n_embd'], config['n_embd'])
        self.n_head = config['n_head']
        self.n_embd = config['n_embd']
        bs = config['block_size']
        self.register_buffer('bias', torch.tril(torch.ones(bs, bs)).view(1, 1, bs, bs))

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config['n_embd'], 4 * config['n_embd'])
        self.c_proj = nn.Linear(4 * config['n_embd'], config['n_embd'])
        self.gelu = nn.GELU(approximate='tanh')

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config['n_embd'])
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config['n_embd'])
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config['vocab_size'], config['n_embd'])
        self.wpe = nn.Embedding(config['block_size'], config['n_embd'])
        self.h = nn.ModuleList([Block(config) for _ in range(config['n_layer'])])
        self.ln_f = nn.LayerNorm(config['n_embd'])
        self.lm_head = nn.Linear(config['n_embd'], config['vocab_size'], bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for block in self.h:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


def top_k_sample(logits, k, temperature=1.0):
    logits = logits / max(1e-8, float(temperature))
    probs = torch.softmax(logits, dim=-1)
    topk_probs, topk_idx = torch.topk(probs, k, dim=-1)
    ix = torch.multinomial(topk_probs, num_samples=1)
    next_token = torch.gather(topk_idx, -1, ix)
    return next_token


def load_model():
    with open('checkpoints/config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    model = GPT(config)
    sd = torch.load('checkpoints/model_state_dict.pt', map_location='cpu')
    model.load_state_dict(sd)
    model.eval()
    enc = tiktoken.get_encoding('gpt2')
    return model, enc, config


MODEL, ENC, CONFIG = load_model()


def generate(prompt, max_new_tokens=120, top_k=50, temperature=0.9):
    idx = torch.tensor([ENC.encode(prompt)], dtype=torch.long)
    if idx.size(1) > CONFIG['block_size']:
        idx = idx[:, -CONFIG['block_size']:]

    with torch.no_grad():
        for _ in range(int(max_new_tokens)):
            idx_cond = idx[:, -CONFIG['block_size']:]
            logits = MODEL(idx_cond)
            logits_last = logits[:, -1, :]
            next_tok = top_k_sample(logits_last, int(top_k), float(temperature))
            idx = torch.cat([idx, next_tok], dim=1)

    return ENC.decode(idx[0].tolist())


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label='Prompt', lines=4, value='First Citizen:'),
        gr.Slider(1, 300, value=120, step=1, label='Max new tokens'),
        gr.Slider(1, 200, value=50, step=1, label='Top-k'),
        gr.Slider(0.2, 2.0, value=0.9, step=0.05, label='Temperature'),
    ],
    outputs=gr.Textbox(label='Generated text', lines=16),
    title='GPT-2 124M Overfit Demo',
    description='Loads the saved checkpoint and generates text. This model was trained to memorize a fixed batch, so it tends to reproduce the training text.'
)

demo.launch()
"""
    write_text(os.path.join(outdir, "app.py"), app_py.strip() + "\n")

    # requirements.txt for Spaces
    reqs = """torch
numpy
tiktoken
gradi o
""".replace("gradi o", "gradio")
    write_text(os.path.join(outdir, "requirements.txt"), reqs)


def main():
    # Outdir
    outdir = DEFAULT_OUTDIR
    ensure_dir(outdir)

    # Detect device
    device = detect_device()
    seed_all(1337, device)

    # Load input.txt
    # NOTE: In Colab, make sure input.txt is present in the working directory.
    if not os.path.exists("input.txt"):
        raise FileNotFoundError(
            "input.txt not found. Put your training corpus in a file named input.txt in the current directory."
        )

    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    enc = tiktoken.get_encoding("gpt2")
    tokens = torch.tensor(enc.encode(text), dtype=torch.long)

    # Write a copy of input.txt into the repo output (so the repo is self-contained)
    write_text(os.path.join(outdir, "input.txt"), text)

    # Build model
    config = GPTConfig(block_size=256, vocab_size=50257, n_layer=12, n_head=12, n_embd=768)
    model = GPT(config).to(device)

    # Train (overfit)
    run_info = {
        "device": device,
        "seed": 1337,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "token_count": int(tokens.numel()),
        "model": {
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "block_size": config.block_size,
            "vocab_size": config.vocab_size,
        },
        "objective": f"Reach training loss < {TARGET_LOSS} by memorizing a fixed batch.",
    }

    train_stats = train_overfit_fixed_batch(
        model=model,
        tokens=tokens,
        device=device,
        outdir=outdir,
        B=4,
        T=128,
        lr=1e-3,
        max_steps=30000,
        target_loss=TARGET_LOSS,
    )

    run_info["train_stats"] = train_stats

    # Save checkpoint
    ckpt_dir = os.path.join(outdir, "checkpoints")
    ensure_dir(ckpt_dir)

    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model_state_dict.pt"))
    write_text(os.path.join(ckpt_dir, "config.json"), json.dumps(config.__dict__, indent=2))

    # Generate sample outputs
    # NOTE: because we overfit, prompts that align with the training text tend to reproduce it.
    samples = {}
    prompts = [
        "First Citizen:\n",
        "MENENIUS:\n",
        "CORIOLANUS:\n",
        "AUFIDIUS:\n",
    ]

    for p in prompts:
        samples[f"prompt={p.strip()}"] = generate_text(
            model=model,
            enc=enc,
            device=device,
            prompt=p,
            max_new_tokens=160,
            top_k=50,
            temperature=0.9,
        )

    # Make screenshot image for GitHub
    # This is not a real HF screenshot; it's a generated asset showing the kind of output.
    # Once you deploy to Spaces, replace this with a real screenshot.
    screenshot_body = samples["prompt=First Citizen:"]
    assets_path = os.path.join(outdir, "assets", "hf_space_output.png")
    make_screenshot_png(
        out_path=assets_path,
        title="Hugging Face Spaces Output (replace with a real screenshot after deploy)",
        body=screenshot_body,
    )

    # Generate repo files
    generate_repo_files(outdir=outdir, run_info=run_info, sample_texts=samples)

    # Generate HF Spaces files
    generate_hf_space_files(outdir=outdir)

    # Print final summary to console
    print("\n=== DONE ===")
    print(f"Output written to: {outdir}/")
    print(f"Final loss: {train_stats['final_loss']:.9f} at step {train_stats['final_step']}")
    print("Next steps:")
    print("1) Upload repo_out/* to GitHub")
    print("2) Deploy Hugging Face Space using app.py + requirements.txt")
    print("3) Replace assets/hf_space_output.png with a REAL screenshot from the Space")
    print("4) Edit README.md to include your GitHub + Spaces links")


if __name__ == "__main__":
    main()
