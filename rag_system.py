import os
import math
from dotenv import load_dotenv
load_dotenv()
from google import genai
from google.genai import types
# ==========================================
# 1. 統一常數設定 (模型對齊)
# ==========================================
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"




import os
import math
from google import genai
from google.genai import types

# ==========================================
# 1. 初始化 Google Gemini Client
# ==========================================
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("=" * 60)
    print("⚠️ 錯誤: 未檢測到 GEMINI_API_KEY 環境變數！")
    print("=" * 60)
    print("請依照以下方式設定您的 Google Gemini API Key:")
    print("  - Windows (PowerShell): $env:GEMINI_API_KEY=\"你的API金鑰\"")
    print("  - Windows (CMD):        set GEMINI_API_KEY=你的API金鑰")
    print("  - macOS / Linux:        export GEMINI_API_KEY=\"你的API金鑰\"")
    print("=" * 60)
    api_key = input("或在此直接輸入您的 Gemini API Key 繼續: ").strip()
    if not api_key:
        print("❌ 未提供 API Key，程式即將結束。")
        exit(1)

try:
    client = genai.Client(api_key=api_key)
except Exception as e:
    print(f"❌ 初始化 Gemini Client 失敗: {e}")
    exit(1)

# ==========================================
# 2. 準備知識庫 (Knowledge Base)
# ==========================================
KNOWLEDGE_BASE = [
    {
        "id": 1,
        "title": "Google Gemini 核心優勢",
        "content": "Google Gemini 是 Google 推出的先進多模態 AI 模型系列。它原生支援文字、程式碼、圖片、音訊和影片等多種模態，具備超長上下文窗口（Context Window），能夠一次處理海量資訊並提供精準分析。"
    },
    {
        "id": 2,
        "title": "什麼是 RAG (檢索增強生成)",
        "content": "RAG (Retrieval-Augmented Generation) 是一種結合資訊檢索與大型語言模型的技術。它先從外部知識庫中檢索與使用者問題相關的文檔片段，然後將這些片段作為上下文（Context）提供給 LLM，讓模型依據事實進行回答，有效減少幻覺（Hallucination）。"
    },
    {
        "id": 3,
        "title": "本專案特色說明",
        "content": "本專案是一個極簡、零框架依賴的 Python RAG 範例。不使用 LangChain 或 LlamaIndex 等重量級框架，完全透過 google-genai 官方 SDK 與純 Python 數學運算（餘弦相似度）來完成 Embedding 與向量檢索。"
    },
    {
        "id": 4,
        "title": "如何設定 Python 環境變數",
        "content": "在 Windows 系統中，可以使用指令 `set GEMINI_API_KEY=your_key` 來設定環境變數。在 Linux 或 macOS 系統中，則使用 `export GEMINI_API_KEY=your_key`。"
    }
]

# ==========================================
# 3. 數學工具：計算餘弦相似度 (Cosine Similarity)
# ==========================================
def cosine_similarity(v1, v2):
    """計算兩個向量之間的餘弦相似度"""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_v1 = math.sqrt(sum(a * a for a in v1))
    norm_v2 = math.sqrt(sum(b * b for b in v2))
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

# ==========================================
# 4. 建立文件的 Embedding 快取
# ==========================================
print("🔄 正在為知識庫建立 Embedding 向量...")
document_embeddings = []

try:
    for doc in KNOWLEDGE_BASE:
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=doc["content"]
        )
        vector = response.embeddings[0].values
        document_embeddings.append({
            "id": doc["id"],
            "title": doc["title"],
            "content": doc["content"],
            "embedding": vector
        })
    print(f"✅ 成功完成 {len(KNOWLEDGE_BASE)} 篇文檔的向量化！\n")
except Exception as e:
    print(f"\n❌ 向量化過程中發生錯誤: {e}")
    print("💡 請確認您的 API Key 是否有效，以及網路連線是否正常。")
    exit(1)

# ==========================================
# 5. RAG 核心檢索與生成函數
# ==========================================
def rag_query(query_text: str, top_k: int = 2):
    """
    1. 將使用者問題進行 Embedding
    2. 計算與知識庫文檔的餘弦相似度並排序
    3. 檢索出最相關的 Top-K 文檔
    4. 將檢索結果與問題組合，送給 Gemini 生成回答
    """
    print(f"🔍 正在檢索與問題最相關的 {top_k} 筆文檔...")
    
    try:
        # 1. 取得問題的 Embedding
        query_response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=query_text
        )
        query_vector = query_response.embeddings[0].values

        # 2. 計算相似度
        scored_docs = []
        for doc in document_embeddings:
            sim = cosine_similarity(query_vector, doc["embedding"])
            scored_docs.append((sim, doc))

        # 依相似度由高到低排序
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        # 3. 取得 Top-K 相關文檔
        retrieved_docs = scored_docs[:top_k]

        # 顯示檢索到的參考來源
        print("\n--- 📚 檢索到的參考文檔 (Context) ---")
        context_texts = []
        for rank, (sim, doc) in enumerate(retrieved_docs, 1):
            print(f"[{rank}] 標題: {doc['title']} (相似度分數: {sim:.4f})")
            print(f"    內容: {doc['content'][:100]}...")
            context_texts.append(f"標題: {doc['title']}\n內容: {doc['content']}")
        print("----------------------------------------\n")

        # 組合 Prompt
        combined_context = "\n\n".join(context_texts)
        prompt = f"""請根據以下提供的參考資料，回答使用者提出的問題。
如果參考資料中沒有答案，請誠實告知無法從資料中找到，並可根據 Gemini 自身的知識庫進行補充說明。

【參考資料】：
{combined_context}

【使用者問題】：
{query_text}

【回答】："""

        # 4. 呼叫 Gemini 模型生成回答
        print(f"🤖 正在使用模型 [{GENERATION_MODEL}] 生成回答...")
        response = client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt
        )
        
        return response.text
    except Exception as e:
        return f"❌ 執行 RAG 檢索生成時發生錯誤: {e}"

# ==========================================
# 6. 主程式互動迴圈
# ==========================================
if __name__ == "__main__":
    print("=" * 60)
    print(" 🚀 歡迎使用極簡、零框架依賴的 Python RAG 系統 (Google Gemini)")
    print("=" * 60)
    print("提示: 您可以輸入任何關於本知識庫的問題，例如：")
    print("  - 什麼是 RAG？")
    print("  - Google Gemini 有什麼核心優勢？")
    print("  - 本專案使用了哪些外部框架？")
    print("  - 輸入 'q' 或 'exit' 結束程式。\n")

    while True:
        try:
            user_input = input("🗣️ 請輸入您的問題: ").strip()
            if user_input.lower() in ["q", "exit", "quit"]:
                print("👋 感謝使用，再見！")
                break
            if not user_input:
                continue
            
            print("-" * 60)
            answer = rag_query(user_input, top_k=2)
            print("\n💡 AI 回答:")
            print(answer)
            print("=" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n👋 程式已終止。")
            break
        except Exception as e:
            print(f"\n❌ 發生錯誤: {e}\n")

import os
import math
from google import genai
from google.genai import types

# ==========================================
# 1. 初始化 Google Gemini Client
# ==========================================
# 請確保已設定環境變數 GEMINI_API_KEY
# 可以在命令提示字元中執行: set GEMINI_API_KEY=your_api_key
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("⚠️ 警告: 未檢測到 GEMINI_API_KEY 環境變數。")
    print("請執行: set GEMINI_API_KEY=你的金鑰 (Windows) 或 export GEMINI_API_KEY=你的金鑰 (Mac/Linux)")
    # 這裡可以讓你直接輸入或由程式引導
    api_key = input("請輸入您的 Google Gemini API Key: ").strip()

client = genai.Client(api_key=api_key)

# ==========================================
# 2. 準備知識庫 (Knowledge Base)
# ==========================================
# 這裡建立幾篇簡單的範例文本作為我們的知識庫
KNOWLEDGE_BASE = [
    {
        "id": 1,
        "title": "Google Gemini 核心優勢",
        "content": "Google Gemini 是 Google 推出的先進多模態 AI 模型系列。它原生支援文字、程式碼、圖片、音訊和影片等多種模態，具備超長上下文窗口（Context Window），能夠一次處理海量資訊並提供精準分析。"
    },
    {
        "id": 2,
        "title": "什麼是 RAG (檢索增強生成)",
        "content": "RAG (Retrieval-Augmented Generation) 是一種結合資訊檢索與大型語言模型的技術。它先從外部知識庫中檢索與使用者問題相關的文檔片段，然後將這些片段作為上下文（Context）提供給 LLM，讓模型依據事實進行回答，有效減少幻覺（Hallucination）。"
    },
    {
        "id": 3,
        "title": "本專案特色說明",
        "content": "本專案是一個極簡、零框架依賴的 Python RAG 範例。不使用 LangChain 或 LlamaIndex 等重量級框架，完全透過 google-genai 官方 SDK 與純 Python 數學運算（餘弦相似度）來完成 Embedding 與向量檢索。"
    },
    {
        "id": 4,
        "title": "如何設定 Python 環境變數",
        "content": "在 Windows 系統中，可以使用指令 `set GEMINI_API_KEY=your_key` 來設定環境變數。在 Linux 或 macOS 系統中，則使用 `export GEMINI_API_KEY=your_key`。"
    }
]

# ==========================================
# 3. 數學工具：計算餘弦相似度 (Cosine Similarity)
# ==========================================
def cosine_similarity(v1, v2):
    """計算兩個向量之間的餘弦相似度"""
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_v1 = math.sqrt(sum(a * a for a in v1))
    norm_v2 = math.sqrt(sum(b * b for b in v2))
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

# ==========================================
# 4. 建立文件的 Embedding 快取
# ==========================================
print("🔄 正在為知識庫建立 Embedding 向量...")
document_embeddings = []

for doc in KNOWLEDGE_BASE:
    # 使用常數定義的 Embedding 模型
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=doc["content"]
    )
    # 提取嵌入向量的值
    vector = response.embeddings[0].values
    document_embeddings.append({
        "id": doc["id"],
        "title": doc["title"],
        "content": doc["content"],
        "embedding": vector
    })
print(f"✅ 成功完成 {len(KNOWLEDGE_BASE)} 篇文檔的向量化！\n")

# ==========================================
# 5. RAG 核心檢索與生成函數
# ==========================================
def rag_query(query_text: str, top_k: int = 2):
    """
    1. 將使用者問題進行 Embedding
    2. 計算與知識庫文檔的餘弦相似度並排序
    3. 檢索出最相關的 Top-K 文檔
    4. 將檢索結果與問題組合，送給 Gemini 生成回答
    """
    print(f"🔍 正在檢索與問題最相關的 {top_k} 筆文檔...")
    
    # 1. 取得問題的 Embedding
    query_response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=query_text
    )
    query_vector = query_response.embeddings[0].values

    # 2. 計算相似度
    scored_docs = []
    for doc in document_embeddings:
        sim = cosine_similarity(query_vector, doc["embedding"])
        scored_docs.append((sim, doc))

    # 依相似度由高到低排序
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # 3. 取得 Top-K 相關文檔
    retrieved_docs = scored_docs[:top_k]

    # 顯示檢索到的參考來源
    print("\n--- 📚 檢索到的參考文檔 (Context) ---")
    context_texts = []
    for rank, (sim, doc) in enumerate(retrieved_docs, 1):
        print(f"[{rank}] 標題: {doc['title']} (相似度分數: {sim:.4f})")
        print(f"    內容: {doc['content'][:100]}...")
        context_texts.append(f"標題: {doc['title']}\n內容: {doc['content']}")
    print("----------------------------------------\n")

    # 組合 Prompt
    combined_context = "\n\n".join(context_texts)
    prompt = f"""請根據以下提供的參考資料，回答使用者提出的問題。
如果參考資料中沒有答案，請誠實告知無法從資料中找到，並可根據 Gemini 自身的知識庫進行補充說明（但需標註）。

【參考資料】：
{combined_context}

【使用者問題】：
{query_text}

【回答】："""

    # 4. 呼叫 Gemini 模型生成回答
    print(f"🤖 正在使用模型 [{GENERATION_MODEL}] 生成回答...")
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )
    
    return response.text

# ==========================================
# 6. 主程式互動迴圈
# ==========================================
if __name__ == "__main__":
    print("=" * 60)
    print(" 🚀 歡迎使用極簡、零框架依賴的 Python RAG 系統 (Google Gemini)")
    print("=" * 60)
    print("提示: 您可以輸入任何關於本知識庫的問題，例如：")
    print("  - 什麼是 RAG？")
    print("  - Google Gemini 有什麼核心優勢？")
    print("  - 本專案使用了哪些外部框架？")
    print("  - 輸入 'q' 或 'exit' 結束程式。\n")

    while True:
        try:
            user_input = input("🗣️ 請輸入您的問題 (輸入 q 或 exit 結束): ").strip().lower()
            if user_input in ["q", "ｑ", "exit", "quit", "離開", "退出"]:
                print("👋 感謝使用，再見！")
                break
            if not user_input:
                continue
            
            print("-" * 60)
            answer = rag_query(user_input, top_k=2)
            print("\n💡 AI 回答:")
            print(answer)
            print("=" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n👋 程式已終止。")
            break
        except Exception as e:
            print(f"\n❌ 發生錯誤: {e}\n")
