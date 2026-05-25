# Amazon Review Sentiment Analysis Pipeline

This project processes Amazon product reviews using Transformer-based sentiment analysis models.

The pipeline:

* Loads large review datasets
* Processes reviews in chunks
* Runs GPU-accelerated sentiment inference
* Saves enriched review datasets with sentiment labels and confidence scores

---

# Current Model

The current model being used:

LiYuan/amazon-review-sentiment-analysis

Initially, the project used:

distilbert-base-uncased-finetuned-sst-2-english

However, that model was trained mainly on SST-2 movie reviews and performed poorly on Amazon/e-commerce reviews. It frequently misclassified positive product reviews because it did not understand product-review-specific language.

The project was later upgraded to an Amazon-review-specific model, which significantly improved:

* sentiment accuracy
* handling of mixed reviews
* confidence calibration
* understanding of product terminology

---

# Features

* GPU acceleration using PyTorch
* Chunk-based processing for large datasets
* Batch inference for faster execution
* Parquet dataset support
* Sentiment score extraction
* Confidence scoring
* Amazon-review-optimized sentiment analysis

---

# Technologies Used

* Python
* HuggingFace Transformers
* PyTorch
* Polars
* Parquet
* GPU CUDA acceleration

---

# Dependencies

Install all dependencies using:

pip install -r requirements.txt

---

# Main Libraries

* transformers
* torch
* polars
* pyarrow
* fastparquet
* accelerate
* sentencepiece
* numpy
* pandas
* scikit-learn

---

# Dataset Processing Flow

1. Load review dataset
2. Split dataset into chunks
3. Run Transformer sentiment inference
4. Extract:

   * sentiment label
   * confidence score
5. Save chunk outputs
6. Merge all processed chunks into final dataset

---

# Output Columns

The final enriched dataset contains:

* combined_review
* sentiment_label
* sentiment_score

---

# Current Improvements

The upgraded Amazon-review model now:

* understands e-commerce language better
* handles mixed reviews more effectively
* produces more reliable confidence scores
* reduces false negatives significantly

---

# Future Improvements

Potential future upgrades:

* Increase max token length to 512
* Add neutral/mixed sentiment class
* Fine-tune custom Amazon-review model
* Confidence thresholding
* Advanced preprocessing and text cleaning
* Review embedding generation
* Semantic recommendation integration

---

# Hardware Support

The pipeline automatically detects:

* NVIDIA GPU (CUDA)
* or falls back to CPU

GPU inference is strongly recommended for large datasets.

---

# Example Run

python addBERT.py

---

# Output

The final processed dataset is saved as:

smallSmartReviews.parquet

with sentiment labels and confidence scores added.
