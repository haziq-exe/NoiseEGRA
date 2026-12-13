"""Frozen story encoders. Use one encoder and one view per reference bank."""
import torch

MODELS = {
    'BGE': ('BAAI/bge-base-en-v1.5', 'a5beb1e3e68b9ab74eb54cfd186867f64f240e1a'),
    'Film plots': ('Jgmorenof/plots-qwen3-embedding-0.6b', 'd30eb7e7038bf0e29da12c3d352c3ec56cd8bb81'),
    'Qwen': ('Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'),
}


def development(text):
    words = text.split()
    return ' '.join(words[len(words)//3:])


class NarrativeEncoder:
    def __init__(self, name, device='cuda'):
        from transformers import AutoModel, AutoTokenizer
        if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError("This experiment requires a GPU")
        repo, rev = MODELS[name]
        self.name = name
        self.first = name == 'BGE'
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.tokenizer.padding_side = 'right' if self.first else 'left'
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(repo, revision=rev, torch_dtype=torch.float16,
                                               use_safetensors=True).to(device).eval()
        self.model.requires_grad_(False)
        self.prefix = '' if self.first else 'Instruct: Retrieve semantically similar text\nQuery:'

    @torch.no_grad()
    def encode(self, texts, batch_size=24, verbose=False):
        if not texts or any(not s.strip() for s in texts) or batch_size < 1:
            raise ValueError("expected nonempty texts and a positive batch size")
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        result = torch.empty(len(order), self.model.config.hidden_size, device=self.model.device)
        self.at_limit = 0
        for j in range(0, len(order), batch_size):
            ix = order[j:j+batch_size]
            inp = self.tokenizer([self.prefix + texts[i] for i in ix], padding=True,
                                 truncation=True, max_length=512, return_tensors='pt')
            self.at_limit += int((inp.attention_mask.sum(1) == 512).sum())
            out = self.model(**inp.to(self.model.device)).last_hidden_state
            result[ix] = out[:, 0 if self.first else -1].float()
            if verbose and j % 1200 == 0:
                print(self.name, 'encoded', j+len(ix), 'of', len(order), flush=True)
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite embeddings")
        return result
