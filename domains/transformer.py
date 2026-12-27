"""Pinned open BERT-tiny SMS classification, actual CPU LoRA/PEFT adaptation.

Only this architecture is accepted. No remote code, pickle or user module is
executed. Downloaded pretrained weights are safetensors at an immutable commit.
"""
import copy
import io
import json
from pathlib import Path
import tempfile
import urllib.request
import zipfile

import numpy as np

from .base import Budget, digest, metrics, paired_gate
from .vision import runtime

MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
SMS_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
CACHE = Path(__file__).resolve().parents[1] / "data" / "domain-cache"


def dependencies():
    torch, _, _ = runtime()
    try:
        from transformers import BertConfig, BertForSequenceClassification, BertTokenizer
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Transformer scenario requires optional requirements-deep.txt (transformers, peft, safetensors).") from exc
    return torch, BertConfig, BertForSequenceClassification, BertTokenizer, LoraConfig, get_peft_model


def download(url, path, limit):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.stat().st_size > limit:
            raise ValueError("Cached source exceeds allowed size")
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": "TaskMint-local-research/1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read(limit + 1)
    if len(content) > limit:
        raise ValueError("Source download exceeds allowed size")
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(content)
    temporary.replace(path)
    return content


def resources():
    root = CACHE / ("bert-" + REVISION)
    hashes = {}
    for filename, limit in [("config.json", 20_000), ("vocab.txt", 500_000), ("model.safetensors", 25_000_000)]:
        data = download(f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}", root / filename, limit)
        hashes[filename] = digest(data)
    return root, hashes


class TransformerAdapter:
    architecture = "taskmint.bert-tiny-sms/1"

    def __init__(self, model, vocab, method="lora"):
        self.model = model.cpu()
        self.vocab = vocab
        self.method = method
        _, _, _, Tokenizer, _, _ = dependencies()
        # A local temporary vocabulary is the sole tokenizer input. This also
        # makes downloaded TaskMint checkpoints independently reloadable.
        with tempfile.TemporaryDirectory(prefix="taskmint-vocab-") as directory:
            path = Path(directory) / "vocab.txt"
            path.write_text(vocab, encoding="utf-8")
            self.tokenizer = Tokenizer.from_pretrained(directory, local_files_only=True, do_lower_case=True)

    @classmethod
    def pretrained(cls, seed=0):
        torch, Config, Model, _, _, _ = dependencies()
        root, hashes = resources()
        torch.manual_seed(seed)
        config = Config.from_pretrained(root, local_files_only=True, num_labels=2)
        if config.hidden_size != 128 or config.num_hidden_layers != 2 or config.num_attention_heads != 2 or config.vocab_size != 30522:
            raise ValueError("Pinned pretrained architecture differs from whitelist")
        model = Model.from_pretrained(root, config=config, local_files_only=True, use_safetensors=True,
                                      trust_remote_code=False)
        return cls(model, (root / "vocab.txt").read_text(encoding="utf-8"), "head_only"), hashes

    def manifest(self):
        return {"architecture": self.architecture, "model_id": MODEL_ID, "revision": REVISION,
                "method": self.method, "classes": ["ham", "spam"], "max_length": 64,
                "vocab": self.vocab, "version": 1}

    def inspect(self):
        return {"architecture": self.architecture, "task": "classification", "device": "cpu",
                "base_model": MODEL_ID, "revision": REVISION, "method": self.method,
                "parameters": sum(p.numel() for p in self.model.parameters()),
                "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                "supported_interventions": ["lora", "fine_tune", "head_only"]}

    def encode(self, texts):
        if len(texts) > 20_000 or any(not isinstance(text, str) or len(text) > 10_000 for text in texts):
            raise ValueError("Expected at most 20000 bounded text strings")
        return self.tokenizer(list(texts), padding="max_length", truncation=True, max_length=64, return_tensors="pt")

    def predict(self, texts):
        torch, *_ = dependencies()
        encoded = self.encode(texts)
        self.model.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, len(texts), 32):
                logits = self.model(**{k: v[start:start + 32] for k, v in encoded.items()}).logits
                predictions.append(torch.softmax(logits, dim=1).numpy())
        return np.concatenate(predictions)

    def evaluate(self, texts, y):
        return metrics(y, self.predict(texts))

    def diagnose(self, texts, y):
        return {"overall_state": "Insufficient evidence", "metrics": self.evaluate(texts, y),
                "reason": "SMS predictive errors do not identify a causal fault; domain adaptation is a tested hypothesis."}

    def propose_interventions(self):
        return [{"id": "lora", "rank": 4, "targets": ["query", "value"], "learning_rate": .001},
                {"id": "head_only", "learning_rate": .001}, {"id": "fine_tune", "learning_rate": .00005}]

    def configure(self, method):
        _, _, _, _, LoraConfig, get_peft_model = dependencies()
        if method not in {"head_only", "lora", "fine_tune"}:
            raise ValueError("Unsupported Transformer intervention")
        if method == "lora":
            self.model = get_peft_model(self.model, LoraConfig(r=4, lora_alpha=8, target_modules=["query", "value"],
                                                             lora_dropout=0., bias="none", modules_to_save=["classifier"]))
        else:
            for name, parameter in self.model.named_parameters():
                parameter.requires_grad = method == "fine_tune" or name.startswith("classifier.")
        self.method = method

    def train(self, texts, y, epochs=1, learning_rate=.001, budget=None, seed=0, emit=lambda e: None):
        torch, *_ = dependencies()
        budget = budget or Budget(60)
        encoded = self.encode(texts)
        labels = torch.tensor(np.asarray(y), dtype=torch.long)
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=learning_rate)
        generator = torch.Generator().manual_seed(seed)
        completed = 0
        for epoch in range(min(max(int(epochs), 0), 12)):
            self.model.train()
            for batch in torch.randperm(len(y), generator=generator).split(32):
                if not budget.available():
                    return completed
                optimizer.zero_grad()
                loss = self.model(**{k: v[batch] for k, v in encoded.items()}, labels=labels[batch]).loss
                loss.backward()
                optimizer.step()
                budget.steps += 1
            completed += 1
            emit({"stage": "train", "epoch": completed, "method": self.method, "training_steps": budget.steps})
        return completed

    def save(self):
        _, _, save = runtime()
        return save({k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()},
                    metadata={"taskmint": json.dumps(self.manifest(), sort_keys=True)})

    @classmethod
    def load(cls, payload):
        from safetensors import SafetensorError
        if not isinstance(payload, bytes) or len(payload) > 30_000_000:
            raise ValueError("Transformer checkpoint exceeds safe format limit")
        torch, load, _ = runtime()
        _, Config, Model, _, _, _ = dependencies()
        try:
            header_size = int.from_bytes(payload[:8], "little")
            if not 2 <= header_size <= 1_000_000:
                raise ValueError("Invalid safetensors header")
            header = json.loads(payload[8:8 + header_size])
            manifest = json.loads(header.get("__metadata__", {}).get("taskmint", "{}"))
            if manifest.get("architecture") != cls.architecture or manifest.get("revision") != REVISION or manifest.get("model_id") != MODEL_ID:
                raise ValueError("Unsupported Transformer architecture or source")
            vocab = manifest["vocab"]
            if not isinstance(vocab, str) or len(vocab) > 500_000 or len(vocab.splitlines()) != 30522:
                raise ValueError("Invalid tokenizer vocabulary")
            config = Config(vocab_size=30522, hidden_size=128, num_hidden_layers=2, num_attention_heads=2,
                            intermediate_size=512, max_position_embeddings=512, num_labels=2)
            adapter = cls(Model(config), vocab, "head_only")
            adapter.configure(manifest["method"])
            state = load(payload)
            expected = adapter.model.state_dict()
            if set(state) != set(expected) or any(state[k].shape != expected[k].shape or state[k].dtype != expected[k].dtype or not torch.isfinite(state[k]).all() for k in state):
                raise ValueError("Invalid Transformer tensors")
            adapter.model.load_state_dict(state, strict=True)
            return adapter
        except (KeyError, TypeError, json.JSONDecodeError, RuntimeError, SafetensorError) as exc:
            raise ValueError("Invalid Transformer checkpoint") from exc

    def verify(self, y, before, after, max_regression=.02):
        return paired_gate(y, before, after, max_regression)


def sms_data(seed, max_rows=1800):
    archive = download(SMS_URL, CACHE / "sms-spam.zip", 500_000)
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        name = next(n for n in source.namelist() if n.endswith("SMSSpamCollection"))
        if source.getinfo(name).file_size > 2_000_000:
            raise ValueError("SMS archive exceeds expected size")
        lines = source.read(name).decode("utf-8").splitlines()
    unique = {}
    for line in lines:
        label, text = line.split("\t", 1)
        key = " ".join(text.lower().split())
        if key not in unique:
            unique[key] = (text, int(label == "spam"))
    texts = np.array([row[0] for row in unique.values()], dtype=object)
    y = np.array([row[1] for row in unique.values()], dtype=np.int64)
    from sklearn.model_selection import train_test_split
    rows = np.arange(len(y))
    if len(rows) > max_rows:
        rows, _ = train_test_split(rows, train_size=max_rows, stratify=y, random_state=seed + 93)
    trainval, test = train_test_split(rows, test_size=.2, stratify=y[rows], random_state=seed)
    train, validation = train_test_split(trainval, test_size=.25, stratify=y[trainval], random_state=seed + 1)
    return texts, y, train, validation, test, digest(archive)


def run_experiment(config, emit=lambda e: None):
    seed = int(config.get("seed", 17))
    budget = Budget(config.get("seconds", 90))
    method = config.get("method", "lora")
    epochs = min(max(int(config.get("epochs", 3)), 1), 12)
    emit({"stage": "load", "domain": "transformer", "message": "Loading pinned open BERT-tiny and public UCI SMS; optional first-run download ~18 MB."})
    original, source_hashes = TransformerAdapter.pretrained(seed)
    texts, y, train, validation, test, archive_hash = sms_data(seed)
    original.configure("head_only")
    original.train(texts[train], y[train], epochs=1, budget=budget, seed=seed, emit=emit)
    original_bytes = original.save()
    candidate = copy.deepcopy(original)
    candidate.configure(method)
    initial_validation = original.evaluate(texts[validation], y[validation])
    candidate.train(texts[train], y[train], epochs=epochs, learning_rate=.00005 if method == "fine_tune" else .001,
                    budget=budget, seed=seed + 2, emit=emit)
    candidate_validation = candidate.evaluate(texts[validation], y[validation])
    candidate_bytes = candidate.save()
    validation_selected = candidate_validation["log_loss"] < initial_validation["log_loss"]
    emit({"stage": "verify", "message": "Candidate frozen; single independent held-out comparison."})
    before, after = original.predict(texts[test]), candidate.predict(texts[test])
    proof = paired_gate(y[test], before, after, float(config.get("max_regression", .02)))
    proof["accepted"] = bool(proof["accepted"] and validation_selected)
    proof["validation_selected"] = validation_selected
    selected = "candidate" if proof["accepted"] else "original"
    emit({"stage": "complete", "selected_role": selected, "accepted": proof["accepted"]})
    return {"domain": "transformer", "status": "completed", "selected_role": selected,
            "adapter": candidate.inspect(), "config": dict(config), "proof": proof,
            "baseline": metrics(y[test], before), "candidate": metrics(y[test], after),
            "validation": {"baseline": initial_validation, "candidate": candidate_validation},
            "diagnosis": {"overall_state": "Insufficient evidence", "reason": "Domain adaptation tested; no causal fault is asserted."},
            "costs": budget.costs(),
            "manifest": {"dataset": "UCI SMS Spam Collection (CC BY 4.0)", "source": SMS_URL, "data_hash": archive_hash,
                         "model": MODEL_ID, "revision": REVISION, "model_license": "Apache-2.0", "model_source_hashes": source_hashes,
                         "seed": seed, "duplicate_policy": "normalized exact text deduplication before any split",
                         "split_hashes": {"train": digest(train), "validation": digest(validation), "test": digest(test)},
                         "split_rows": {"train": len(train), "validation": len(validation), "test": len(test)},
                         "test_access_count": 1, "original_hash": digest(original_bytes), "candidate_hash": digest(candidate_bytes),
                         "initialization": "pretrained BERT encoder, fresh two-class head trained one epoch",
                         "device": "cpu", "cuda_tested": False},
            "artifact_blobs": [{"role": role, "filename": f"bert-sms-{role}.safetensors", "format": "safetensors", "payload": payload}
                               for role, payload in [("original", original_bytes), ("candidate", candidate_bytes)]]}
