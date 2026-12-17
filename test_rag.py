import os
import sys

# 模擬測試
from rag_system import client, document_embeddings, cosine_similarity, rag_query

def test_system():
    print("🧪 開始執行 RAG 系統自動化驗證...")
    
    # 1. 檢查 Embedding 數量
    assert len(document_embeddings) == 4, f"知識庫數量應為 4，實際為 {len(document_embeddings)}"
    print("✅ 知識庫向量化數量正確 (4 篇)")

    # 2. 測試餘弦相似度
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    assert abs(cosine_similarity(v1, v2) - 1.0) < 1e-5, "相同向量相似度應為 1.0"
    print("✅ 餘弦相似度數學計算正確")

    # 3. 測試 RAG 檢索與回答 (如果沒有設定 API Key，這步會跳過或需要 Key)
    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key:
        print("🤖 檢測到 API Key，正在測試 RAG 生成...")
        question = "什麼是 RAG？"
        answer = rag_query(question, top_k=2)
        print(f"❓ 測試問題: {question}")
        print(f"💡 測試回答: {answer}")
        assert len(answer) > 0, "回答不應為空"
        print("✅ RAG 檢索與生成測試成功！")
    else:
        print("⚠️ 未檢測到 GEMINI_API_KEY，跳過遠端 API 整合測試。")

    print("🎉 所有基礎驗證完成！")

if __name__ == "__main__":
    test_system()
