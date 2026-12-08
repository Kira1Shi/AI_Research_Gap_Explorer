import logging
from functools import lru_cache
from threading import Lock

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger("ml-service")
router = APIRouter()
encoder_lock = Lock()
BASE = "allenai/specter2_base"
ADAPTER = "allenai/specter2"
BATCH_SIZE = 8


class PaperText(BaseModel):
    title: str = Field(min_length=1)
    abstract: str = Field(min_length=1)


class EmbeddingRequest(BaseModel):
    items: list[PaperText] = Field(min_length=1, max_length=25)


@lru_cache(maxsize=1)
def load_encoder():
    """Load and cache the tokenizer and SPECTER2 encoder."""
    from adapters import AutoAdapterModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE)
    model = AutoAdapterModel.from_pretrained(BASE)
    model.load_adapter(ADAPTER, source="hf", load_as="proximity", set_active=True)
    return tokenizer, model.eval()


@router.post("/embeddings")
def embed_papers(request: EmbeddingRequest) -> dict:
    """Encode batches of scientific articles as 768-dimensional vectors."""
    try:
        import torch

        with encoder_lock, torch.inference_mode():
            tokenizer, model = load_encoder()
            texts = [item.title + tokenizer.sep_token + item.abstract for item in request.items]
            chunks = []
            for start in range(0, len(texts), BATCH_SIZE):
                batch = tokenizer(
                    texts[start:start + BATCH_SIZE],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                    return_token_type_ids=False,
                )
                chunks.append(model(**batch).last_hidden_state[:, 0, :].float().cpu().numpy())
            vectors = np.concatenate(chunks, axis=0)
            if vectors.shape != (len(texts), 768) or not np.isfinite(vectors).all():
                raise ValueError("Invalid SPECTER2 output")
    except Exception as error:
        logger.exception("SPECTER2 encoding failed")
        raise HTTPException(
            status_code=503,
            detail="Не удалось вычислить эмбеддинги SPECTER2. Проверьте доступ ML Service к Hugging Face и повторите.",
        ) from error
    return {"embeddings": vectors.tolist()}
