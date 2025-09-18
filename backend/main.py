from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from llama_index.core import VectorStoreIndex, Settings, QueryBundle, StorageContext
from llama_index.core.schema import NodeWithScore
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.llms.huggingface import HuggingFaceLLM
from transformers import AutoTokenizer
from llama_index.core import set_global_tokenizer
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

from src.utils import format_docs
from src.prompt_llamaIndex import prompt

from dotenv import load_dotenv
import os
import chromadb
from typing import List, Optional

# ===== env =====
load_dotenv()

app = FastAPI()

# ===== CORS (frontend) =====
origins = [
    "http://localhost",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_ID = "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B"

# HuggingFace LLM (CPU)
llm = HuggingFaceLLM(
    model_name=MODEL_ID,
    tokenizer_name=MODEL_ID,
    device_map="cpu",
    model_kwargs={
        "low_cpu_mem_usage": True,  # 로딩 안정화
    },
    # NOTE: LlamaIndex HF LLM은 max_new_tokens를 최상위 인자로!
    max_new_tokens=256,
    generate_kwargs={
        "temperature": 0.6,
        "top_p": 0.9,
        "repetition_penalty": 1.2,
        "do_sample": True,
    },
)

# 토크나이저를 LlamaIndex 글로벌 토크나이저로 설정(토큰 카운팅/슬라이싱 안정)
set_global_tokenizer(AutoTokenizer.from_pretrained(MODEL_ID).encode)

# LlamaIndex 전역 설정
Settings.llm = llm

# # ===== LLM =====
# # Docker compose 내부 통신: 서비스명으로 접근
# llm = Ollama(
#     model="mistral:latest",
#     base_url="http://ollama_dev:11434",
#     temperature=0.1,
#     request_timeout=360000,
# )

# ===== Embedding =====
embed_model = HuggingFaceEmbedding(model_name="dragonkue/BGE-m3-ko")
Settings.embed_model = embed_model
Settings.llm = llm

# ===== Vector Store: Chroma (파일 영속) =====
# 영속 디렉토리 (compose에 ./backend/vector_store:/app/vector_store 마운트되어 있음)
PERSIST_DIR = "/app/vector_store/chroma"
os.makedirs(PERSIST_DIR, exist_ok=True)

# 하나의 컬렉션 이름을 고정
COLLECTION_NAME = "chatbot_docs"

chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# ===== Custom Postprocessor (옵션) =====
class CustomPostprocessor(BaseNodePostprocessor):
    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle]
    ) -> List[NodeWithScore]:
        print("========== Custom Postprocessor ==========")
        for n in nodes:
            print(f"file_name: {n.metadata.get('file_name', 'N/A')}")
        print("Query Bundle:", query_bundle)
        return nodes

node_postprocessors = [
    CustomPostprocessor(),
    MetadataReplacementPostProcessor(target_metadata_key="window"),
]

# ===== Index / Query Engine =====
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 비어있는 컬렉션이어도 생성 가능
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    storage_context=storage_context,
)

query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=10,
    node_postprocessors=node_postprocessors,
)

# 프롬프트 업데이트
query_engine.update_prompts(prompt)

# ===== Request schema (프론트와 합의: query 키 사용) =====
class ChatRequest(BaseModel):
    query: str

@app.post("/chat/")
async def chat(req: ChatRequest):
    q = req.query
    try:
        ans = query_engine.query(q)          # Response 객체
        text = (getattr(ans, "response", None) or str(ans) or "").strip()

        if not text or text.lower().startswith("empty response"):
            fb = llm.complete(q)             # CompletionResponse
            return {"answer": fb.text.strip() if hasattr(fb, "text") else str(fb).strip()}

        return {"answer": text}
    except Exception as e:
        print("Chat error:", e)
        try:
            fb = llm.complete(q)
            return {"answer": fb.text.strip() if hasattr(fb, "text") else str(fb).strip()}
        except Exception as ee:
            print("LLM fallback error:", ee)
            return {"error": str(ee)}