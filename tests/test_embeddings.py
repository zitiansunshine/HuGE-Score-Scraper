import sys
import types

from huge_rag.embeddings import MedCPTEmbedder


def test_cross_encoder_reuses_pytorch_weights_without_safetensors_download(monkeypatch):
    captured = {}

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_name):
            captured["tokenizer_model"] = model_name
            return cls()

    class FakeModel:
        @classmethod
        def from_pretrained(cls, model_name, **kwargs):
            captured["model_name"] = model_name
            captured["model_kwargs"] = kwargs
            return cls()

        def to(self, device):
            captured["device"] = device
            return self

        def eval(self):
            captured["eval"] = True

    fake_transformers = types.SimpleNamespace(
        AutoModelForSequenceClassification=FakeModel,
        AutoTokenizer=FakeTokenizer,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    embedder = MedCPTEmbedder(cross_model="ncbi/MedCPT-Cross-Encoder")
    tokenizer, model = embedder._load_cross()

    assert isinstance(tokenizer, FakeTokenizer)
    assert isinstance(model, FakeModel)
    assert captured == {
        "tokenizer_model": "ncbi/MedCPT-Cross-Encoder",
        "model_name": "ncbi/MedCPT-Cross-Encoder",
        "model_kwargs": {"use_safetensors": False},
        "device": "cpu",
        "eval": True,
    }
