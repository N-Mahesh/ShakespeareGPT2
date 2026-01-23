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

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config['vocab_size'], config['n_embd']),
            wpe = nn.Embedding(config['block_size'], config['n_embd']),
            h   = nn.ModuleList([Block(config) for _ in range(config['n_layer'])]),
            ln_f= nn.LayerNorm(config['n_embd']),
        ))
        self.lm_head = nn.Linear(config['n_embd'], config['vocab_size'], bias=False)

        # weight tying
        self.transformer.wte.weight = self.lm_head.weight

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)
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
