from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from config import (
    CHROMA_PATH,
    EMBEDDING_MODEL,
    TIMEOUT_SECONDS,
    RAG_TOP_K
)
from data_loader import load_json
from schemas import (
    KnowledgeDocument,
    KnowledgeSearchResult,
    KnowledgeInput,
)
from functools import lru_cache
from hashlib import sha256

from langchain_openai import OpenAIEmbeddings
import logging

from langchain_core.tools import tool

from errors import ErrorCode
from responses import (
    success_response,
    error_response,
)

logger = logging.getLogger(__name__)


COLLECTION_NAME = "travel_knowledge"


def load_knowledge_documents() -> list[KnowledgeDocument]:
    """Завантажує та валідує документи бази знань."""

    raw_documents = load_json("knowledge.json")

    documents = [
        KnowledgeDocument.model_validate(document)
        for document in raw_documents
    ]

    if len(documents) < 8:
        raise ValueError(
            "База знань повинна містити щонайменше 8 документів"
        )

    ids = [document.id for document in documents]

    if len(ids) != len(set(ids)):
        raise ValueError(
            "База знань містить дублікати ID"
        )

    return documents


def create_chroma_client(
    db_path: Path = CHROMA_PATH
) -> chromadb.ClientAPI:
    """Створює клієнт персистентної векторної бази даних."""

    db_path = Path(db_path)

    db_path.mkdir(
        parents=True,
        exist_ok=True
    )

    return chromadb.PersistentClient(
        path=str(db_path)
    )


def get_knowledge_collection(
    db_path: Path = CHROMA_PATH
) -> Collection:
    """Створює або отримує наявну колекцію документів."""

    client = create_chroma_client(db_path)

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )


@lru_cache(maxsize=1)
def get_embedding_model() -> OpenAIEmbeddings:
    """Створює та кешує клієнт embedding-моделі."""

    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        request_timeout=TIMEOUT_SECONDS,
        max_retries=0
    )


def embed_documents(
    documents: list[KnowledgeDocument]
) -> list[list[float]]:
    """Перетворює документи бази знань на embeddings."""

    if not documents:
        return []

    embedding_model = get_embedding_model()

    texts = [
        document.content
        for document in documents
    ]

    return embedding_model.embed_documents(texts)


def embed_query(query: str) -> list[float]:
    """Перетворює пошуковий запит на embedding."""

    query = query.strip()

    if not query:
        raise ValueError(
            "Пошуковий запит не може бути порожнім"
        )

    embedding_model = get_embedding_model()

    return embedding_model.embed_query(query)


def calculate_document_hash(
    document: KnowledgeDocument
) -> str:
    """Створює унікальний відбиток вмісту документа."""

    payload = document.model_dump_json()

    return sha256(
        payload.encode("utf-8")
    ).hexdigest()


def create_document_metadata(
    document: KnowledgeDocument
) -> dict[str, str]:
    """Формує metadata для збереження у ChromaDB."""

    metadata = {
        "title": document.title,
        "category": document.category,
        "source": document.source,
        "content_hash": calculate_document_hash(document),
        "embedding_model": EMBEDDING_MODEL
    }

    if document.city is not None:
        metadata["city"] = document.city

    return metadata


def get_documents_to_index(
    collection: Collection,
    documents: list[KnowledgeDocument]
) -> list[KnowledgeDocument]:
    """Визначає нові та змінені документи."""

    existing = collection.get(
        include=["metadatas"]
    )

    existing_metadata = dict(
        zip(
            existing["ids"],
            existing["metadatas"] or []
        )
    )

    documents_to_index = []

    for document in documents:

        metadata = existing_metadata.get(document.id)

        if metadata is None:

            documents_to_index.append(document)
            continue

        if (
            metadata.get("content_hash")
            != calculate_document_hash(document)
            or metadata.get("embedding_model")
            != EMBEDDING_MODEL
        ):

            documents_to_index.append(document)

    return documents_to_index


def index_knowledge_base(
    db_path: Path = CHROMA_PATH
) -> dict[str, int]:
    """Індексує нові та змінені документи бази знань."""

    documents = load_knowledge_documents()

    collection = get_knowledge_collection(db_path)

    documents_to_index = get_documents_to_index(
        collection,
        documents
    )

    if documents_to_index:

        embeddings = embed_documents(
            documents_to_index
        )

        collection.upsert(
            ids=[
                document.id
                for document in documents_to_index
            ],
            documents=[
                document.content
                for document in documents_to_index
            ],
            embeddings=embeddings,
            metadatas=[
                create_document_metadata(document)
                for document in documents_to_index
            ]
        )

    return {
        "total_documents": len(documents),
        "indexed_documents": len(documents_to_index),
        "skipped_documents": (
            len(documents) - len(documents_to_index)
        ),
        "collection_count": collection.count()
    }

def search_documents(
    query: str,
    top_k: int = RAG_TOP_K,
    db_path: Path = CHROMA_PATH
) -> list[KnowledgeSearchResult]:
    """Знаходить найбільш релевантні документи."""

    validated = KnowledgeInput(query=query)

    if top_k <= 0:
        raise ValueError(
            "top_k має бути більше нуля"
        )

    collection = get_knowledge_collection(db_path)

    document_count = collection.count()

    if document_count == 0:
        return []

    # Не запитуємо більше документів, ніж є в колекції
    limit = min(top_k, document_count)

    # Перетворюємо запит на embedding
    query_embedding = embed_query(validated.query)

    # Виконуємо семантичний пошук
    response = collection.query(
        query_embeddings=[query_embedding],
        n_results=limit,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    ids = response["ids"]
    documents = response["documents"]
    metadatas = response["metadatas"]
    distances = response["distances"]

    if (
        not ids
        or documents is None
        or metadatas is None
        or distances is None
    ):
        return []

    results = []

    # Обробляємо результати одного пошукового запиту
    for document_id, content, metadata, distance in zip(
        ids[0],
        documents[0],
        metadatas[0],
        distances[0],
        strict=True
    ):

        if content is None or metadata is None:
            continue

        result = KnowledgeSearchResult(
            id=document_id,
            title=str(metadata["title"]),
            category=str(metadata["category"]),
            city=(
                str(metadata["city"])
                if metadata.get("city") is not None
                else None
            ),
            content=content,
            source=str(metadata["source"]),
            distance=float(distance)
        )

        results.append(result)

    return results


@tool(args_schema=KnowledgeInput)
def search_knowledge(query: str) -> str:
    """
    Виконує семантичний пошук у туристичній базі знань.

    Використовуй цей інструмент, коли потрібна інформація про:
    - туристичні рекомендації та путівники міст;
    - правила в'їзду та перебування;
    - громадський транспорт;
    - туристичне страхування;
    - безпеку під час подорожей;
    - поради щодо планування бюджету;
    - альтернативні активності під час поганої погоди.

    Не використовуй для отримання прогнозу погоди,
    актуальних валютних курсів, розрахунку бюджету
    або пошуку вартості туристичних пам'яток.
    Для цього існують спеціалізовані інструменти.

    База знань містить навчальні статичні документи,
    а не актуальну інформацію з інтернету.

    Приклади запитів:
    - Як користуватися метро в Барселоні?
    - Які загальні правила в'їзду до Шенгенської зони?
    - Що відвідати в Барселоні під час дощу?
    - Як заощадити під час подорожі?
    """

    try:

        results = search_documents(query)

        if not results:

            return error_response(
                ErrorCode.KNOWLEDGE_NOT_FOUND,
                "У базі знань не знайдено документів"
            )

        return success_response({
            "query": query,
            "count": len(results),
            "documents": [
                result.model_dump(mode="json")
                for result in results
            ],
            "source": "travel_knowledge_base",
            "is_live_data": False
        })

    except Exception:

        logger.exception(
            "Knowledge retrieval failed"
        )

        return error_response(
            ErrorCode.RETRIEVAL_ERROR,
            "Не вдалося виконати пошук у базі знань"
        )