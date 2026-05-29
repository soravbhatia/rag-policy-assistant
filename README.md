# RAG-Based Clinical Policy Assistant
### LangChain + Azure OpenAI — Medi-Cal Managed Care

![Python](https://img.shields.io/badge/Python-3.10-blue)
![LangChain](https://img.shields.io/badge/LangChain-0.1.x-green)
![Azure OpenAI](https://img.shields.io/badge/Azure-OpenAI%20GPT--4-orange)

---

## Business Problem

Care management staff at a Medi-Cal health plan spent **12+ minutes per policy lookup** navigating 500+ pages of clinical policy PDFs. With hundreds of lookups per day across the UM department, this was a significant drain on capacity that should have been spent on member care.

## Solution

RAG (Retrieval-Augmented Generation) pipeline that lets staff type questions in plain English and get accurate, cited answers in under 30 seconds — drawn directly from the plan's current policy documents.

## Results

| Metric | Before | After |
|--------|--------|-------|
| Average policy lookup time | 12 minutes | Under 2 minutes |
| Improvement | | **83% reduction** |
| Hallucination rate | N/A | ~0% (answer-from-docs only) |

## How It Works

```
Staff types question
        ↓
Question embedded → vector search against policy knowledge base
        ↓
Top 4 most relevant policy chunks retrieved
        ↓
GPT-4 reads chunks + question → generates plain-language answer with citation
        ↓
Answer shown to staff (with source document + section)
```

**Why RAG instead of fine-tuning?**  
Clinical policies update quarterly. RAG means the knowledge base updates without retraining the model — just re-index the new documents. Fine-tuning would require a new training run every policy cycle.

**Why temperature=0?**  
Policy questions have right and wrong answers. Temperature=0 minimizes randomness and hallucination — accuracy is more important than creativity in healthcare policy Q&A.

## Quick Start (Demo Mode — no Azure credentials needed)

```bash
pip install langchain openai faiss-cpu pypdf

python rag_policy_assistant.py --demo
```

## Full Production Setup

```bash
# Set environment variables
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"
export AZURE_OPENAI_API_KEY="your-api-key"

# Add your policy PDFs to policy_documents/
# Then run
python rag_policy_assistant.py
```

## Files

```
rag_policy_assistant/
├── rag_policy_assistant.py     ← Main pipeline (index + query + demo)
├── policy_documents/           ← Put your policy PDFs here
│   └── sample_policies.txt     ← Fictional Duckburg Health Plan policies
└── vectorstore/                ← Auto-created when you run indexing
```

## Architecture Note on PHI

This system is architected so that **member PHI never enters any prompt.**  
Staff ask general policy questions ("Does member X need a PA for MRI?") — the system answers the policy question; it does not process member records.  
Azure OpenAI enterprise contract ensures no data is used for model training.

## Sample Questions the System Handles

- *"Does Mickey Mouse need prior authorization for an MRI?"*  
- *"How many PT visits are covered without a PA?"*  
- *"What documentation do I need for a DME request?"*  
- *"What's the turnaround time for urgent authorization requests?"*

## Author

**Sorav Bhatia** — Applied AI Scientist | Healthcare ML  
[Portfolio](https://huggingface.co/spaces/sb384/sorav-bhatia-portfolio)
