# 🚀 極簡、零框架依賴的 Python + Google Gemini API 基礎 RAG 問答系統

本專案提供一個**完全不使用第三方框架**（如 LangChain、LlamaIndex、Chroma 等）的純 Python 實作範例，教你如何從零開始用官方 `google-genai` SDK 打造一個高效的 **RAG (Retrieval-Augmented Generation) 問答系統**。

---

## 📂 專案結構

```text
py-rag/
├── rag_system.py      # RAG 核心實作（內含知識庫、向量化、餘弦相似度檢索與 Gemini 生成）
├── test_rag.py        # 自動化測試腳本
├── requirements.txt   # 專案相依套件清單
├── .env.example       # 環境變數範本檔
├── .gitignore         # Git 忽略清單（保護 .env 不被上傳）
└── README.md          # 說明文件
```

---

## ⚙️ 核心特色

1. **零框架依賴**：僅使用 Python 標準庫 (`math`) 與官方 `google-genai` SDK。
2. **自動載入 `.env`**：透過 `python-dotenv` 自動讀取設定檔，免除手動設定作業系統環境變數的煩惱。
3. **文本向量化 (Embedding)**：透過 Google `gemini-embedding-001` 模型將知識庫與使用者問題轉為向量。
4. **向量檢索 (Vector Search)**：自行實作**餘弦相似度 (Cosine Similarity)** 計算，無需安裝重量級向量資料庫。
5. **檢索增強生成 (Generation)**：結合最相關的 Context 片段與 `gemini-2.5-flash` 模型進行精準回答，大幅減少 AI 幻覺。

---

## 🛠️ 快速開始

### 1. 安裝依賴套件
```bash
pip install google-genai python-dotenv
```

### 2. 設定 `.env` 檔案
在專案根目錄建立一個 `.env` 檔案（或複製 `.env.example` 為 `.env`），並填入您的 Google Gemini API Key：

```env
GEMINI_API_KEY=你的真實API金鑰
```

### 3. 執行 RAG 互動問答系統
```bash
python rag_system.py
```

---

## 💻 核心程式碼預覽 (`rag_system.py`)

```python
import os
import math
from dotenv import load_dotenv
from google import genai

# 自動載入 .env 檔案
load_dotenv()
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# 1. 知識庫與 Embedding
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents="要向量化的文字"
)
vector = response.embeddings[0].values

# 2. 計算餘弦相似度
def cosine_similarity(v1, v2):
    dot_product = sum(a * b for a, b in zip(v1, v2))
    norm_v1 = math.sqrt(sum(a * a for a in v1))
    norm_v2 = math.sqrt(sum(b * b for b in v2))
    return dot_product / (norm_v1 * norm_v2) if norm_v1 and norm_v2 else 0.0

# 3. 結合 Context 呼叫 Gemini 生成
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=f"根據以下資料回答問題：\n{context}\n\n問題：{query}"
)
```

---

## 📄 授權
MIT License

