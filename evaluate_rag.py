from RAG_flow import load_rag_pipeline
from eval_data import eval_questions

from datasets import Dataset
from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge

print("Loading RAG pipeline...")
rag_chain, retriever, llm = load_rag_pipeline()

questions = []
answers = []
contexts = []
ground_truths = []

print("Running evaluation...\n")

for item in eval_questions:
    q = item["question"]
    gt = item["ground_truth"]

    # Get answer from RAG
    result = rag_chain.invoke(q)

    # If result is dict or string
    if isinstance(result, dict):
        answer = result.get("result", str(result))
    else:
        answer = str(result)

    # Get retrieved docs properly
    docs = retriever.invoke(q)
    if isinstance(docs, list) and isinstance(docs[0], str):
        retrieved_contexts = docs
    else:
        retrieved_contexts = [doc.page_content for doc in docs]

    questions.append(q)
    answers.append(answer)
    contexts.append(retrieved_contexts)
    ground_truths.append(gt)

# Create Dataset
data = Dataset.from_dict({
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": ground_truths
})

# --- Evaluation using BLEU and ROUGE ---
bleu_scores = []
rouge = Rouge()
rouge_scores = []

for ans, gt in zip(answers, ground_truths):
    # BLEU
    reference = [gt.split()]
    candidate = ans.split()
    bleu = sentence_bleu(reference, candidate)
    bleu_scores.append(bleu)

    # ROUGE
    rouge_res = rouge.get_scores(ans, gt)[0]
    rouge_scores.append(rouge_res)

# Compute averages
avg_bleu = sum(bleu_scores) / len(bleu_scores)
avg_rouge1 = sum([r['rouge-1']['f'] for r in rouge_scores]) / len(rouge_scores)
avg_rouge2 = sum([r['rouge-2']['f'] for r in rouge_scores]) / len(rouge_scores)
avg_rougeL = sum([r['rouge-l']['f'] for r in rouge_scores]) / len(rouge_scores)

print("\n--- RAG Evaluation Results ---")
print(f"Average BLEU: {avg_bleu:.4f}")
print(f"Average ROUGE-1 F1: {avg_rouge1:.4f}")
print(f"Average ROUGE-2 F1: {avg_rouge2:.4f}")
print(f"Average ROUGE-L F1: {avg_rougeL:.4f}")
