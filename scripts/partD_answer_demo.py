from src.assistant import answer

for q in ["My food came 40 minutes later than promised, do I get anything?",
          "Can I pay cash for a 4,500 rupee party order?",
          "What does ZPOL-GC-04 say?",
          "Do you deliver to London?",
          "What is the capital of France?"]:
    r = answer(q)
    print(f"\nQ: {q}\n  refused={r['refused']} top_similarity={r['top_similarity']:.3f} sources={r['sources']}\n  A: {r['answer']}")