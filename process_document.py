#!/usr/bin/env python
"""
Multimodal RAG pipeline using RAGAnything + LightRAG with local Ollama models.

Processes documents (PDF, DOCX, etc.) through Docling parser and ingests
text, images, tables, and equations into a LightRAG knowledge graph.
All inference runs locally via Ollama — no cloud API key required.

Models used (must be pulled in Ollama first):
  LLM:       qwen2.5:7b   (entity/relation extraction, querying)
  VLM:       llava:7b     (image and chart description)
  Embedding: nomic-embed-text  (768-dim vector embeddings)

Usage:
  .venv\\Scripts\\python.exe process_document.py "path/to/file.pdf" --parser docling
"""

import os
import argparse
import asyncio
import logging
import logging.config
from functools import partial
from pathlib import Path
import sys
import base64

sys.path.append(str(Path(__file__).parent.parent))

from lightrag.llm.ollama import ollama_embed, _ollama_model_if_cache
from lightrag.utils import EmbeddingFunc, logger, set_verbose_debug
from raganything import RAGAnything, RAGAnythingConfig

from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=False)


def configure_logging():
    log_dir = os.getenv("LOG_DIR", os.getcwd())
    log_file_path = os.path.abspath(os.path.join(log_dir, "raganything_example.log"))

    print(f"\nRAGAnything example log file: {log_file_path}\n")
    os.makedirs(os.path.dirname(log_file_path) or ".", exist_ok=True)

    log_max_bytes = int(os.getenv("LOG_MAX_BYTES", 10485760))
    log_backup_count = int(os.getenv("LOG_BACKUP_COUNT", 5))

    logging.config.dictConfig(
        {
            "version": 1,
            "disable_existing_loggers": False,
            "formatters": {
                "default": {"format": "%(levelname)s: %(message)s"},
                "detailed": {"format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"},
            },
            "handlers": {
                "console": {
                    "formatter": "default",
                    "class": "logging.StreamHandler",
                    "stream": "ext://sys.stderr",
                },
                "file": {
                    "formatter": "detailed",
                    "class": "logging.handlers.RotatingFileHandler",
                    "filename": log_file_path,
                    "maxBytes": log_max_bytes,
                    "backupCount": log_backup_count,
                    "encoding": "utf-8",
                },
            },
            "loggers": {
                "lightrag": {
                    "handlers": ["console", "file"],
                    "level": "INFO",
                    "propagate": False,
                },
            },
        }
    )

    logger.setLevel(logging.INFO)
    set_verbose_debug(os.getenv("VERBOSE", "false").lower() == "true")


async def process_with_rag(
    file_path: str,
    output_dir: str,
    ollama_host: str,
    working_dir: str = None,
    parser: str = None,
):
    llm_model = os.getenv("LLM_MODEL", "qwen2.5:7b")
    vision_model = os.getenv("VISION_MODEL", "llava:7b")
    embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    embedding_dim = int(os.getenv("EMBEDDING_DIM", "768"))

    config = RAGAnythingConfig(
        working_dir=working_dir or "./data/rag_storage",
        parser=parser,
        parse_method="auto",
        enable_image_processing=True,
        enable_table_processing=True,
        enable_equation_processing=True,
    )

    def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        return _ollama_model_if_cache(
            llm_model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            host=ollama_host,
            **kwargs,
        )

    def vision_model_func(
        prompt,
        system_prompt=None,
        history_messages=[],
        image_data=None,
        messages=None,
        **kwargs,
    ):
        # Pre-built messages format (multimodal query path)
        if messages:
            # Extract any base64 image data from OpenAI-style image_url messages
            image_inputs = []
            text_prompt = prompt
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                content = msg.get("content", "")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict):
                            if part.get("type") == "text":
                                text_prompt = part.get("text", prompt)
                            elif part.get("type") == "image_url":
                                url = part.get("image_url", {}).get("url", "")
                                if url.startswith("data:image"):
                                    b64 = url.split(",", 1)[-1]
                                    image_inputs.append(b64)
            return _ollama_model_if_cache(
                vision_model,
                text_prompt,
                system_prompt=system_prompt,
                history_messages=[],
                image_inputs=image_inputs or None,
                host=ollama_host,
                **kwargs,
            )
        # Single image format (image description path)
        elif image_data:
            return _ollama_model_if_cache(
                vision_model,
                prompt,
                system_prompt=system_prompt,
                history_messages=[],
                image_inputs=[image_data],
                host=ollama_host,
                **kwargs,
            )
        # Pure text fallback
        else:
            return llm_model_func(prompt, system_prompt, history_messages, **kwargs)

    embedding_func = EmbeddingFunc(
        embedding_dim=embedding_dim,
        max_token_size=8192,
        func=partial(
            ollama_embed.func,
            embed_model=embedding_model,
            host=ollama_host,
        ),
    )

    rag = RAGAnything(
        config=config,
        llm_model_func=llm_model_func,
        vision_model_func=vision_model_func,
        embedding_func=embedding_func,
    )

    await rag.process_document_complete(
        file_path=file_path, output_dir=output_dir, parse_method="auto"
    )

    logger.info("\nQuerying processed document:")

    for query in [
        "What is the main content of the document?",
        "What are the key topics discussed?",
    ]:
        logger.info(f"\n[Text Query]: {query}")
        result = await rag.aquery(query, mode="hybrid")
        logger.info(f"Answer: {result}")

    logger.info("\n[Multimodal Query]: Analyzing performance data in context of document")
    result = await rag.aquery_with_multimodal(
        "Compare this performance data with any similar results mentioned in the document",
        multimodal_content=[
            {
                "type": "table",
                "table_data": """Method,Accuracy,Processing_Time
                            RAGAnything,95.2%,120ms
                            Traditional_RAG,87.3%,180ms
                            Baseline,82.1%,200ms""",
                "table_caption": "Performance comparison results",
            }
        ],
        mode="hybrid",
    )
    logger.info(f"Answer: {result}")


def main():
    parser = argparse.ArgumentParser(description="Multimodal RAG with local Ollama models")
    parser.add_argument("file_path", help="Path to the document to process")
    parser.add_argument("--working_dir", "-w", default="./data/rag_storage")
    parser.add_argument("--output", "-o", default="./output")
    parser.add_argument(
        "--ollama-host",
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama host URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--parser",
        default=os.getenv("PARSER", "docling"),
        help="Parser: docling, mineru, paddleocr",
    )

    args = parser.parse_args()

    if args.output:
        os.makedirs(args.output, exist_ok=True)

    asyncio.run(
        process_with_rag(
            args.file_path,
            args.output,
            args.ollama_host,
            args.working_dir,
            args.parser,
        )
    )


if __name__ == "__main__":
    configure_logging()

    print("RAGAnything — Local Ollama Mode")
    print("=" * 30)
    print("Processing document with multimodal RAG pipeline")
    print("=" * 30)

    main()
