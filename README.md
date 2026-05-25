# Reimagine — AI-Powered Product Recommendation Intelligence

> Turning millions of Amazon reviews into structured recommendation intelligence using scalable NLP pipelines, GPU-accelerated Transformer inference, and intelligent retrieval systems.

---

# Project Vision

Reimagine is a large-scale AI recommendation system designed to transform raw Amazon product and review datasets into meaningful recommendation intelligence.

The goal is not just keyword search.

The system is being engineered to:
- understand product intent
- analyze customer sentiment
- extract trustworthy review signals
- rank products intelligently
- support scalable recommendation pipelines

This project combines:
- large-scale data engineering
- NLP
- information retrieval
- transformer inference
- GPU acceleration
- recommendation-system architecture

---

# Dataset Source

Amazon Reviews 2023 Dataset:

https://amazon-reviews-2023.github.io/

The dataset contains:
- millions of Amazon products
- tens of millions of reviews
- metadata
- ratings
- helpful votes
- verified purchase information

---

# Current Dataset Scale

## Product Dataset
- ~1.6 million products

## Review Dataset
Original:
- ~43 million reviews

Optimized Smart Review Dataset:
- ~14 million high-quality reviews

---

# Core Pipeline Architecture

```text
Raw Amazon Dataset
        ↓
Data Cleaning & Filtering
        ↓
Product / Review Optimization
        ↓
Search Index Construction
        ↓
Transformer Sentiment Analysis
        ↓
Structured Sentiment Features
        ↓
Recommendation Intelligence Layer
```

---

# Major Engineering Features

## 1. Large-Scale Data Processing

The project handles extremely large datasets using:
- Polars lazy processing
- parquet storage
- chunk-based execution
- streaming workflows

This avoids RAM overflow and allows scalable processing on consumer hardware.

---

## 2. Intelligent Review Reduction

Instead of processing all 43 million reviews blindly, the pipeline intelligently selects high-quality reviews using:
- helpful votes
- verified purchase status
- per-product ranking

Only the most meaningful reviews are retained.

This reduced the dataset from:

```text
43M → 14M reviews
```

while preserving valuable sentiment information.

---

## 3. GPU-Accelerated Transformer Inference

The project supports:
- CUDA GPU acceleration
- automatic CPU fallback
- chunked Transformer inference
- batched processing

Tested on:
- NVIDIA GTX 1650
- CUDA acceleration via PyTorch

---

## 4. Amazon-Optimized Sentiment Analysis

Initially, the project used:

```text
distilbert-base-uncased-finetuned-sst-2-english
```

However, this model was trained on SST-2 movie reviews and performed poorly on Amazon/e-commerce review language.

The pipeline was later upgraded to:

```text
LiYuan/amazon-review-sentiment-analysis
```

This dramatically improved:
- product-review understanding
- sentiment realism
- mixed-review handling
- confidence calibration
- technical product terminology interpretation

---

# Why The Model Upgrade Was Necessary

Movie-review sentiment models frequently misclassified ecommerce reviews.

Examples:

| Review Phrase | Actual Meaning | SST-2 Interpretation |
|---|---|---|
| "perfect replacement" | positive | often negative |
| "worked out of the box" | positive | inconsistent |
| "huge heatsink" | positive technical context | sometimes negative |
| "hard to find batteries" | positive purchase satisfaction | sometimes negative |

The Amazon-trained model understands:
- product terminology
- ecommerce review patterns
- customer satisfaction language
- technical hardware discussions

much more effectively.

---

# Search & Retrieval System

The project includes a custom retrieval engine capable of:
- natural language product search
- keyword intent matching
- n-gram search handling
- scalable indexing
- top-k product retrieval

---

# BM25-Based Retrieval

The retrieval system uses:
- BM25 ranking
- cached index files
- persistent indexing
- intelligent ranking

This improved:
- search relevance
- keyword prioritization
- retrieval realism

Example:

```text
Query:
"hp wireless mouse"
```

Correctly prioritizes:
- wireless mouse products
- HP-related products
- meaningful product matches

instead of random keyword collisions.

---

# Scalable Index Architecture

Indexes are cached separately from datasets.

This means:
- indexes are built once
- future launches become extremely fast
- search latency is reduced dramatically

The system automatically:
- checks if cached indexes exist
- loads them if available
- rebuilds only when necessary

---

# Technologies Used

## Core Stack

- Python
- Polars
- PyTorch
- HuggingFace Transformers
- Scikit-learn
- NumPy
- Pandas

---

## Storage & Data

- Apache Parquet
- LazyFrame Processing
- Chunked Storage

---

## Machine Learning

- Transformer Models
- GPU Inference
- Batch Processing
- CUDA Acceleration

---

## Retrieval

- TF-IDF
- BM25
- Cosine Similarity
- N-Gram Search

---

# Performance Engineering

The project was heavily optimized for:
- low RAM usage
- GPU utilization
- scalable inference
- chunk processing
- persistent indexing

---

# Transformer Processing Optimizations

Implemented optimizations include:
- chunk-based inference
- batch processing
- truncation handling
- GPU acceleration
- cached model loading
- progress tracking
- ETA estimation
- chunk merging workflows

---

# Dataset Outputs

The enriched review datasets contain:
- review text
- sentiment predictions
- confidence scores
- review metadata
- helpful vote information
- verified purchase data

Example output columns:

| Column | Purpose |
|---|---|
| combined_review | merged review text |
| review_sentiment | predicted review sentiment |
| sentiment_confidence | model confidence |
| helpful_vote | review usefulness |
| verified_purchase | trust signal |

---

# Current Pipeline Capabilities

The system currently supports:

✅ Large-scale parquet processing  
✅ GPU Transformer inference  
✅ Amazon-review sentiment analysis  
✅ Search indexing  
✅ BM25 retrieval  
✅ Chunk-based processing  
✅ Cached index loading  
✅ Intelligent review filtering  
✅ CUDA acceleration  
✅ Structured sentiment enrichment  

---

# Engineering Challenges Solved

## RAM Optimization
Large datasets were redesigned into:
- parquet workflows
- lazy execution
- chunk pipelines

to avoid system crashes.

---

## Search Scalability
Indexes were separated into reusable cached files to eliminate repeated recomputation.

---

## GPU Stability
Transformer inference was redesigned around:
- batch sizing
- chunk execution
- CUDA-safe workloads

---

## Dataset Quality
Low-quality and redundant reviews were removed intelligently using:
- helpful votes
- purchase verification
- ranking logic

---

# Future Roadmap

## Planned Improvements

### Sentiment System
- neutral/mixed sentiment handling
- confidence thresholding
- custom fine-tuned Amazon model
- better calibration

---

### Recommendation Engine
- product-level sentiment aggregation
- review-weighted scoring
- recommendation ranking
- semantic retrieval
- embedding-based search

---

### Infrastructure
- distributed GPU inference
- multi-machine chunk processing
- vector database integration
- API deployment

---

# Example Pipeline Execution

```bash
python addBERT.py
```

---

# Example Output

```text
AMAZON SENTIMENT DATASET COMPLETE

Final Shape: (87,262, 11)

New Columns Added:
- review_sentiment
- sentiment_confidence
```

---

# Hardware Compatibility

Automatically supports:
- NVIDIA CUDA GPUs
- CPU fallback

GPU inference is strongly recommended for large-scale processing.

---

# Repository Structure

```text
Reimagine/
│
├── data/
│   ├── processed/
│   ├── testData/
│   └── indexes/
│
├── scripts/
│   ├── preprocess_reviews.py
│   ├── create_smart_reviews.py
│   ├── addBERT.py
│   └── create_test_data.py
│
├── retrieval/
│   └── search_engine.py
│
└── README.md
```

---

# Project Philosophy

This project focuses heavily on:
- scalability
- realistic system engineering
- optimization
- modular architecture
- production-style pipelines

The goal is not merely building a demo.

The goal is building a recommendation intelligence system that can realistically scale to millions of products and reviews.

---

# Author

Ashutosh Kumar  
ECE Student | Robotics & AI Enthusiast | Full-Stack + ML Builder

Focus Areas:
- AI Systems
- Recommendation Engines
- Robotics
- NLP
- Large-Scale Data Engineering
- GPU Computing

---

# Final Note

This project evolved from simple dataset experimentation into a large-scale AI recommendation infrastructure project involving:
- transformer inference
- GPU acceleration
- intelligent retrieval
- scalable data engineering
- recommendation-system architecture

And this is still only the beginning 😭🔥