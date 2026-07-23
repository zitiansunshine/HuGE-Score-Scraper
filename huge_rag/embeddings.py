from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class MedCPTEmbedder:
    def __init__(
        self,
        *,
        query_model: str = "ncbi/MedCPT-Query-Encoder",
        article_model: str = "ncbi/MedCPT-Article-Encoder",
        cross_model: str = "ncbi/MedCPT-Cross-Encoder",
        device: str = "cpu",
    ) -> None:
        self.query_model_name = query_model
        self.article_model_name = article_model
        self.cross_model_name = cross_model
        self.device = device
        self._query_tokenizer = None
        self._query_model = None
        self._article_tokenizer = None
        self._article_model = None
        self._cross_tokenizer = None
        self._cross_model = None

    def embed_query(self, query: str) -> list[float]:
        tokenizer, model = self._load_query()
        return self._encode(tokenizer, model, [query], max_length=64)[0]

    def embed_documents(
        self,
        texts: Sequence[str],
        titles: Sequence[str] | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        tokenizer, model = self._load_article()
        titles = titles or [""] * len(texts)
        pairs = [[title, text] for title, text in zip(titles, texts, strict=True)]
        return self._encode(tokenizer, model, pairs, max_length=512)

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        import torch

        tokenizer, model = self._load_cross()
        pairs = [[query, text] for text in texts]
        encoded = tokenizer(
            pairs,
            truncation=True,
            padding=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            logits = model(**encoded).logits.squeeze(-1)
        return torch.sigmoid(logits).detach().cpu().tolist()

    def _load_cross(self):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._cross_model is None:
            self._cross_tokenizer = AutoTokenizer.from_pretrained(self.cross_model_name)
            self._cross_model = AutoModelForSequenceClassification.from_pretrained(
                self.cross_model_name,
                # MedCPT publishes this checkpoint as pytorch_model.bin. Explicitly
                # select that file so Transformers does not start a second,
                # background safetensors conversion and download.
                use_safetensors=False,
            ).to(self.device)
            self._cross_model.eval()
        return self._cross_tokenizer, self._cross_model

    def _load_query(self):
        from transformers import AutoModel, AutoTokenizer

        if self._query_model is None:
            self._query_tokenizer = AutoTokenizer.from_pretrained(self.query_model_name)
            self._query_model = AutoModel.from_pretrained(self.query_model_name).to(self.device)
            self._query_model.eval()
        return self._query_tokenizer, self._query_model

    def _load_article(self):
        from transformers import AutoModel, AutoTokenizer

        if self._article_model is None:
            self._article_tokenizer = AutoTokenizer.from_pretrained(self.article_model_name)
            self._article_model = AutoModel.from_pretrained(self.article_model_name).to(self.device)
            self._article_model.eval()
        return self._article_tokenizer, self._article_model

    def _encode(self, tokenizer, model, inputs: Sequence, *, max_length: int) -> list[list[float]]:
        import torch

        encoded = tokenizer(
            list(inputs),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            output = model(**encoded).last_hidden_state[:, 0, :]
        values = output.detach().cpu().numpy()
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        normalized = values / np.maximum(norms, 1e-12)
        return normalized.astype(float).tolist()
