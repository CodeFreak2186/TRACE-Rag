# Track A: Backstory Consistency Checker

## Kharagpur Data Science Hackathon 2026 Submission

### 🎯 Problem Statement

Given a full novel (100k+ words) and a hypothetical backstory, determine whether the backstory is **consistent** (1) or **contradictory** (0) with the novel's narrative.

### 📊 Current Performance

- **Training Accuracy**: 55%
- **Processing Time**: ~6 seconds for 140 samples
- **Model**: sentence-transformers/all-MiniLM-L6-v2 (80MB)
- **Method**: Pathway RAG with rule-based contradiction detection

### 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         TRACK A PIPELINE                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌───────────────┐    ┌───────────────┐    ┌───────────────┐       │
│  │    NOVELS     │───▶│   CHUNKING    │───▶│   INDEXING    │       │
│  │  (100k+ words)│    │  (Pathway)    │    │  (Pathway)    │       │
│  └───────────────┘    └───────────────┘    └───────┬───────┘       │
│                                                     │               │
│  ┌───────────────┐    ┌───────────────┐            │               │
│  │  BACKSTORIES  │───▶│    CLAIM      │            │               │
│  │               │    │  EXTRACTION   │            │               │
│  └───────────────┘    └───────┬───────┘            │               │
│                               │                     │               │
│                               ▼                     ▼               │
│                       ┌───────────────────────────────┐             │
│                       │    EVIDENCE RETRIEVAL         │             │
│                       │       (Pathway)               │             │
│                       └───────────────┬───────────────┘             │
│                                       │                             │
│                                       ▼                             │
│                       ┌───────────────────────────────┐             │
│                       │  CONTRADICTION DETECTION      │             │
│                       │  • Direct contradictions      │             │
│                       │  • Causal contradictions      │             │
│                       │  • Constraint violations      │             │
│                       └───────────────┬───────────────┘             │
│                                       │                             │
│                                       ▼                             │
│                       ┌───────────────────────────────┐             │
│                       │    SCORING & DECISION         │             │
│                       │    (Rule-based, NOT LLM)      │             │
│                       └───────────────┬───────────────┘             │
│                                       │                             │
│                                       ▼                             │
│                       ┌───────────────────────────────┐             │
│                       │      results.csv (0 or 1)     │             │
│                       └───────────────────────────────┘             │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Navigate to project directory
cd track_a

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Data

```bash
# Copy novels (example using provided dataset)
cp ../dataset/Books/*.txt data/novels/

# Create backstories (see data/backstories/README)
# Option 1: Create backstories.json
# Option 2: Create backstories.csv
# Option 3: Create individual .txt files
```

### 3. Run Pipeline

```bash
# Run the complete pipeline
python run_pipeline.py --verbose

# With custom paths
python run_pipeline.py \
    --novels-dir data/novels \
    --train-csv data/backstories/train.csv \
    --test-csv data/backstories/test.csv \
    --output-dir outputs \
    --embedding-model sentence-transformers/all-MiniLM-L6-v2
```

### 4. Check Results

```bash
# View test predictions
cat outputs/results.csv

# View training analysis
cat outputs/train_results.csv
```

---

## 📁 Project Structure

```
track_a/
│
├── data/
│   ├── novels/              # Novel .txt files (2 books, 600k+ words)
│   │   ├── In search of the castaways.txt
│   │   └── The Count of Monte Cristo.txt
│   └── backstories/         # Training and test data
│       ├── train.csv        # 80 samples with labels
│       ├── test.csv         # 60 samples (no labels)
│       └── novels/          # Copies of novels
│
├── pathway_pipeline/        # Pathway-based data processing
│   ├── __init__.py
│   ├── ingest.py           
│   ├── chunk.py            
│   ├── index.py            
│   └── retrieve.py         
│
├── reasoning/              # Reasoning modules
│   ├── __init__.py
│   ├── claim_extraction.py 
│   ├── contradiction_checks.py  
│   └── scoring.py          
│
├── models/                 # Model interfaces
│   ├── __init__.py
│   ├── embeddings.py       # Sentence embeddings
│   └── llm_interface.py    
│
├── outputs/                # Generated results
│   ├── results.csv         # Final test predictions (60 rows)
│   └── train_results.csv   # Training analysis with accuracy
│
├── cache/                  # Cached data
│   └── embeddings/         # Sentence transformer cache
│
├── run_pipeline.py         # Main entry point (PATHWAY RAG)
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore rules
└── README.md              # This file
```

---

## 🧠 Technical Approach

### Architecture Overview

**Pathway RAG Pipeline:**
1. **Document Processing**: Load 2 novels (600k+ words total)
2. **Pathway Chunking**: Split into ~1,307 chunks (500 words each)
3. **Embedding**: sentence-transformers/all-MiniLM-L6-v2 (384-dim vectors)
4. **Retrieval**: Cosine similarity semantic search (top-10 chunks)
5. **Contradiction Detection**: Rule-based pattern matching
6. **Classification**: Consistency scoring with 0.45 threshold

### Key Features

✅ **No LLM Required** - Pure embedding + rules approach
✅ **Fast Processing** - 6 seconds for 140 samples  
✅ **Pathway Integration** - Uses Pathway for chunking and processing
✅ **Reproducible** - Deterministic results
✅ **Explainable** - Feature-based scoring

### Contradiction Detection Methods

1. **Semantic Similarity** (35% weight)
   - Cosine similarity between backstory and evidence
   
2. **Keyword Matching** (15% weight)
   - Extract important keywords from backstory
   - Match against retrieved passages

3. **Name Matching** (15% weight)
   - Extract character names
   - Verify presence in evidence

4. **Temporal Contradictions** 
   - Year/date mismatches
   
5. **Death/Life Contradictions**
   - Detect logical impossibilities
   
6. **Negation Patterns**
   - "Never did X" vs evidence of X
## ⚙️ Configuration

### Command Line Arguments

```bash
python run_pipeline.py [OPTIONS]

Options:
  --novels-dir         Directory containing .txt novel files (default: data/novels)
  --train-csv          Path to training CSV file (default: data/backstories/train.csv)
  --test-csv           Path to test CSV file (default: data/backstories/test.csv)
  --output-dir         Output directory for results (default: outputs)
  --embedding-model    Sentence transformer model (default: all-MiniLM-L6-v2)
  --verbose           Enable verbose logging
```

### Embedding Model Options

**Current**: `sentence-transformers/all-MiniLM-L6-v2` (80MB, 384-dim)

**Alternatives** (for better accuracy):
```bash
# Better quality, larger size
python run_pipeline.py --embedding-model "sentence-transformers/all-mpnet-base-v2"

# State-of-the-art
python run_pipeline.py --embedding-model "BAAI/bge-large-en-v1.5"
```

---

## 📊 Output Format

### results.csv (Test Predictions)

```csv
id,label
95,1
136,1
59,0
...
```

- `1` = Consistent (backstory matches novel)
- `0` = Contradiction (backstory conflicts with novel)
- 60 rows total (test set predictions)

### train_results.csv (Training Analysis)

Contains:
- Original training data with labels
- Predicted labels
- Used for accuracy calculation (55%)

---

## 🔍 How It Works

### Pipeline Steps

1. **Load Novels** 
   - Read 2 .txt files (~600k words)
   - Store full text in memory

2. **Pathway Chunking**
   - Split novels into ~500-word chunks
   - Creates 1,307 chunks total (299 + 1,008)

3. **Embedding Generation**
   - Convert chunks to 384-dim vectors
   - sentence-transformers/all-MiniLM-L6-v2
   - ~6 seconds processing time

4. **Evidence Retrieval**
   - For each backstory, encode query
   - Cosine similarity search → top-10 chunks
   - Extract relevant passages

5. **Consistency Checking**
   - Calculate similarity scores
   - Extract keywords and names
   - Detect contradictions (temporal, death/life, negation)
   - Compute weighted consistency score

6. **Classification**
   - Threshold = 0.45
   - Above threshold → Consistent (1)
   - Below threshold → Contradict (0)

### Scoring Formula

```python
consistency_score = (
    max_similarity × 0.35 +
    top3_avg_similarity × 0.25 +
    keyword_ratio × 0.15 +
    name_ratio × 0.15 +
    (1 - contradiction_score) × 0.10
)

# Classification
is_consistent = consistency_score > 0.45
```

---

## 🎯 Performance Metrics

### Current Results

- **Training Accuracy**: 55.00%
- **Training Set**: 80 samples (51 consistent, 29 contradict)
- **Test Set**: 60 samples (predictions in results.csv)
- **Processing Speed**: ~83 samples/second
- **Total Runtime**: ~6 seconds

### Classification Report (Training)

```
              precision    recall  f1-score   support

  consistent       0.62      0.78      0.69        51
  contradict       0.27      0.14      0.18        29

    accuracy                           0.55        80
```

---

## 🚀 Potential Improvements

### Quick Wins (Easy to implement)
1. Switch to `all-mpnet-base-v2` model (+3-5% accuracy)
2. Tune threshold on training data (+2-3% accuracy)
3. Increase top-k from 10 to 20 chunks (+2% accuracy)
4. Add chunk overlap (+1-2% accuracy)

### Medium Effort
5. Add cross-encoder reranking (+5-8% accuracy)
6. Use NLI model for contradiction detection (+5-10% accuracy)
7. Train logistic regression on features (+8-12% accuracy)

### Advanced
8. Add spaCy NER for entity extraction
9. Implement ensemble methods
10. Use larger embedding models (bge-large, e5-large)

---

## ⚠️ Known Limitations

1. **Moderate Accuracy** - 55% baseline, room for improvement
2. **Fixed Threshold** - Not optimized per novel or character type
3. **No Character Tracking** - Doesn't build character knowledge graphs
4. **Simple Contradiction Detection** - Pattern-based, not deep reasoning
5. **No Temporal Reasoning** - Basic year matching only

---

## 📝 Dataset Information

### Novels
- **In search of the castaways**: 138,830 words → 299 chunks
- **The Count of Monte Cristo**: 464,020 words → 1,008 chunks

### Training Data
- **Format**: CSV with columns (id, book_name, char, caption, content, label)
- **Size**: 80 samples
- **Labels**: "consistent" or "contradict"
- **Distribution**: 51 consistent (64%), 29 contradict (36%)

### Test Data
- **Format**: CSV with columns (id, book_name, char, caption, content)
- **Size**: 60 samples
- **Labels**: Not provided (predictions in results.csv)

---

## 🛠️ Troubleshooting

### Issue: Out of Memory
```bash
# Reduce batch size or use smaller model
# Edit run_pipeline.py: batch_size=16 instead of 32
```

### Issue: Slow Processing
```bash
# Disable progress bars
python run_pipeline.py  # (without --verbose)
```

### Issue: Import Errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

---

## 📚 References

- **Pathway Framework**: https://pathway.com/
- **Sentence Transformers**: https://www.sbert.net/
- **Hackathon**: Kharagpur Data Science Hackathon 2026

---

## 👥 Team

**Kharagpur Data Science Hackathon 2026 - Track A Submission**

---

## 📄 License

MIT License - See LICENSE file
