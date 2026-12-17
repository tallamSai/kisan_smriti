"""Guard the event rule: Param 2 Embedding is the only model the product may use."""

import re
from pathlib import Path

BANNED = [
    "transformers", "sentence_transformers", "openai", "anthropic", "cohere",
    "google.generativeai", "google.genai", "torch", "onnxruntime", "langdetect",
    "langid", "fasttext", "spacy", "stanza", "polyglot", "ollama", "llama_cpp",
    "vllm", "tensorflow", "keras", "jax", "gensim",
]
PRODUCT_DIRS = ["src", "evaluation"]
IMPORT = re.compile(r"^\s*(?:from|import)\s+([\w.]+)", re.MULTILINE)
# The one file allowed to run model weights locally: it may load only Param 2 Embedding.
LOCAL_RUNNER = "local_param2.py"
LOCAL_ALLOWED = {"torch", "transformers"}


def test_no_banned_imports():
    root = Path(__file__).resolve().parents[1]
    for d in PRODUCT_DIRS:
        for f in (root / d).rglob("*.py"):
            text = f.read_text(encoding="utf-8")
            for mod in IMPORT.findall(text):
                top = mod.split(".")[0]
                if f.name == LOCAL_RUNNER and top in LOCAL_ALLOWED:
                    continue
                assert mod not in BANNED and top not in BANNED, f"{f}: imports {mod}"
                assert top != "sklearn" or d == "evaluation", f"{f}: keyword baselines are evaluation-only"


def test_only_embed_module_calls_the_api():
    root = Path(__file__).resolve().parents[1]
    for d in PRODUCT_DIRS:
        for f in (root / d).rglob("*.py"):
            text = f.read_text(encoding="utf-8")
            if "/embeddings" in text:
                assert f.name == "embed.py", f"{f} calls the embeddings endpoint directly"


def test_only_embed_module_makes_http_calls():
    root = Path(__file__).resolve().parents[1]
    for d in PRODUCT_DIRS:
        for f in (root / d).rglob("*.py"):
            mods = IMPORT.findall(f.read_text(encoding="utf-8"))
            if any(m.split(".")[0] in {"httpx", "requests", "urllib3", "aiohttp", "http"} for m in mods):
                assert f.name == "embed.py", f"{f} makes HTTP calls; only embed.py may"


def test_local_runner_loads_only_param2():
    root = Path(__file__).resolve().parents[1]
    text = (root / "src" / "kisan_smriti" / LOCAL_RUNNER).read_text(encoding="utf-8")
    assert 'MODEL_ID = "bharatgenai/Param2-Embedding-1.4B"' in text
    # every from_pretrained call loads MODEL_ID, never a literal of another model
    for call in re.findall(r"from_pretrained\(([^,)]+)", text):
        assert call.strip() == "MODEL_ID", call
    assert text.count("from_pretrained(") == 2


def test_audit_and_crop_tools_do_not_import_embedding_or_engine():
    root = Path(__file__).resolve().parents[1]
    for name in ("src/kisan_smriti/audit.py", "src/kisan_smriti/crops.py",
                 "src/scripts/build_audit.py", "evaluation/audit_check.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert not re.search(r"\b(embed|engine|local_param2|embed_texts)\b", "\n".join(
            line for line in text.splitlines() if line.startswith(("import ", "from "))
        )), name
