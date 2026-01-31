import asyncio
import base64
import json
import os
import pyaudio
import websockets
from qdrant_client import QdrantClient, models
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from dotenv import load_dotenv

# ========================
# 1. Configuration
# ========================
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
MODEL = "gpt-realtime-mini" 
URL = f"wss://api.openai.com/v1/realtime?model={MODEL}"

FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 24000
CHUNK = 1024

# ========================
# 2. Qdrant & Embedding Setup
# ========================
q_client = QdrantClient(path="./qdrant_db")
COLLECTION_NAME = "user_info"

# Initialize Embeddings
embeddings_model = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-large-en",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": False}
)

def get_embedding(text: str):
    return embeddings_model.embed_query(text)

# --- NEW: Data Ingestion Logic ---
def initialize_database():
    """Ensure collection exists and has initial data."""
    if not q_client.collection_exists(COLLECTION_NAME):
        print("Creating collection and seeding data...")
        q_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
        )
        
        # Your specific data
        data_text = (
            "Nimals email adress is nimala@gmail.com. Kamal also uses it. "
            "Yenasys is an Omni Channel Customer Messaging Platform who built this Chatbot Platform. "
            "The LOLC Credit Card Chatbot was developed and deployed by Yenasys. "
            "Web Site: www.yenasys.com"
        )
        
        vector = get_embedding(data_text)
        q_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(id=1, vector=vector, payload={"content": data_text})
            ]
        )
        print("Database ready.")
    else:
        print("Database already exists. Skipping ingestion.")

def get_context(query: str):
    query_vector = get_embedding(query)
    search_result = q_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=1
    ).points
    return search_result[0].payload["content"] if search_result else "No specific context found."

# ========================
# 3. Audio Streaming Class
# ========================
class RealtimeAudio:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.input_stream = self.p.open(
            format=FORMAT, channels=CHANNELS, rate=RATE, input=True, frames_per_buffer=CHUNK
        )
        self.output_stream = self.p.open(
            format=FORMAT, channels=CHANNELS, rate=RATE, output=True, frames_per_buffer=CHUNK
        )

    async def mic_worker(self, ws):
        try:
            while True:
                data = self.input_stream.read(CHUNK, exception_on_overflow=False)
                await ws.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(data).decode("utf-8")
                }))
                await asyncio.sleep(0)
        except Exception as e:
            print(f"Mic worker stopped: {e}")

    def play_audio(self, audio_bytes):
        self.output_stream.write(audio_bytes)

# ========================
# 4. Voice RAG Loop
# ========================
async def run_voice_rag():
    audio_handler = RealtimeAudio()
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "OpenAI-Beta": "realtime=v1"
    }

    async with websockets.connect(URL, additional_headers=headers) as ws:
        # Initial Setup
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": "You are a helpful assistant for Yenasys. Use the provided context to answer questions about Nimal, Kamal, and LOLC.",
                "voice": "alloy",
                "turn_detection": {"type": "server_vad"},
                "input_audio_transcription": {"model": "whisper-1"}
            }
        }))

        print("\n--- Connected! You can now ask about Nimal, Kamal, or Yenasys ---")
        asyncio.create_task(audio_handler.mic_worker(ws))

        async for message in ws:
            event = json.loads(message)
            
            # Dynamic Context Retrieval
            if event["type"] == "conversation.item.input_audio_transcription.completed":
                user_query = event.get("transcript", "").strip()
                if user_query:
                    print(f"\n[User]: {user_query}")
                    context = get_context(user_query)
                    
                    # Update session with fetched data
                    await ws.send(json.dumps({
                        "type": "session.update",
                        "session": {
                            "instructions": f"Current Context: {context}. Use this to answer the user accurately."
                        }
                    }))

            elif event["type"] == "response.audio.delta":
                audio_handler.play_audio(base64.b64decode(event["delta"]))
            
            elif event["type"] == "response.audio_transcript.delta":
                print(event["delta"], end="", flush=True)

if __name__ == "__main__":
    # First, setup the database
    initialize_database()
    
    # Then, run the voice assistant
    try:
        asyncio.run(run_voice_rag())
    except KeyboardInterrupt:
        print("\nStopped.")