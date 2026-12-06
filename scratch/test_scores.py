from app.rag.chunker import pack_paragraphs, split_into_paragraphs
from app.rag.ingest import read_notes_file
from app.rag.vector_store import build_vector_store
from app.rag.embeddings import embed_text
from app.rag.search import cosine_similarity
from app.config import CHUNK_SIZE

raw = read_notes_file("eval/fixtures/test_notes.txt")
chunks = pack_paragraphs(split_into_paragraphs(raw), max_chunk_size=CHUNK_SIZE, merge_paragraphs=False)
store = build_vector_store(chunks, "eval_store.pkl")

QUESTIONS = [
    "what's my grocery list?",
    "when is my dentist appointment?",
    "when is rent due?",
    "what do I need to do about the fence?",
    "what's my hyrox training on Thursday?",
    "my name is Rohil",
    "hello!",
    "thanks, that's all",
    "good morning",
    "how are you?",
    "what's the weather like?",
    "I'm tired today",
    "what should I eat for dinner?",
    "Once in my grocery list",
    "what's in my grocery list"
]

for q in QUESTIONS:
    q_vec = embed_text(q)
    best = max(cosine_similarity(q_vec, emb) for _, emb in store)
    print(f"{best:.2f}  {q}")