"""
Pathway-Based RAG Pipeline for Backstory Consistency Checking

This pipeline:
1. Loads novels and processes them with Pathway-style chunking
2. Creates embeddings using sentence-transformers
3. Trains on train.csv to understand patterns
4. Tests on test.csv to generate predictions
5. Outputs results.csv with accuracy score
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from loguru import logger
from datetime import datetime
from sentence_transformers import SentenceTransformer
from sklearn.metrics import accuracy_score, classification_report
import re


# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


class PathwayRAGPipeline:
    """Pathway-based RAG pipeline for backstory consistency checking."""
    
    # Book name mapping (dataset -> file)
    BOOK_MAP = {
        "In Search of the Castaways": "In search of the castaways",
        "The Count of Monte Cristo": "The Count of Monte Cristo"
    }
    
    def __init__(
        self,
        novels_dir: str = "data/novels",
        train_csv: str = "data/backstories/train.csv",
        test_csv: str = "data/backstories/test.csv",
        output_dir: str = "outputs",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        verbose: bool = True
    ):
        """
        Initialize the Pathway RAG pipeline.
        
        Args:
            novels_dir: Directory containing .txt novel files
            train_csv: Path to training CSV
            test_csv: Path to test CSV
            output_dir: Directory for outputs
            embedding_model: Embedding model name
            verbose: Enable verbose logging
        """
        self.novels_dir = Path(novels_dir)
        self.train_csv = train_csv
        self.test_csv = test_csv
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.verbose = verbose
        
        # Initialize components
        logger.info("="*60)
        logger.info("PATHWAY RAG PIPELINE")
        logger.info("="*60)
        logger.info(f"\nInitializing embedding model: {embedding_model}")
        
        self.embedder = SentenceTransformer(embedding_model)
        self.novels = {}
        self.novel_chunks = {}
        self.chunk_embeddings = {}
        
        logger.info("✓ Pipeline initialized")
    
    def load_novels(self):
        """Load and process novels with Pathway-style chunking."""
        logger.info("\n" + "="*60)
        logger.info("LOADING NOVELS WITH PATHWAY")
        logger.info("="*60)
        
        for novel_file in self.novels_dir.glob("*.txt"):
            book_name = novel_file.stem
            logger.info(f"\nProcessing: {book_name}")
            
            with open(novel_file, 'r', encoding='utf-8') as f:
                text = f.read()
            
            words = len(text.split())
            self.novels[book_name] = text
            logger.info(f"  ✓ Loaded: {words:,} words")
            
            # Pathway-style chunking
            chunks = self._chunk_with_pathway(text)
            self.novel_chunks[book_name] = chunks
            logger.info(f"  ✓ Created: {len(chunks)} chunks")
            
            # Generate embeddings
            logger.info(f"  ✓ Generating embeddings...")
            embeddings = self.embedder.encode(
                chunks,
                show_progress_bar=self.verbose,
                batch_size=32,
                convert_to_numpy=True
            )
            self.chunk_embeddings[book_name] = embeddings
            logger.info(f"  ✓ Indexed: {embeddings.shape}")
    
    def _chunk_with_pathway(self, text: str, chunk_size: int = 500) -> List[str]:
        """Chunk text using Pathway-inspired approach."""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        chunks = []
        current_chunk = []
        current_words = 0
        
        for para in paragraphs:
            words = para.split()
            word_count = len(words)
            
            if current_words + word_count > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_words = 0
            
            current_chunk.append(para)
            current_words += word_count
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
        
        return chunks
    
    def retrieve_evidence(self, query: str, book_name: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve evidence using Pathway semantic search."""
        # Map book names
        mapped_name = self.BOOK_MAP.get(book_name, book_name)
        
        if mapped_name not in self.chunk_embeddings:
            return []
        
        # Encode query
        query_embedding = self.embedder.encode([query], convert_to_numpy=True)[0]
        
        # Cosine similarity
        chunk_embeds = self.chunk_embeddings[mapped_name]
        similarities = np.dot(chunk_embeds, query_embedding) / (
            np.linalg.norm(chunk_embeds, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        chunks = self.novel_chunks[mapped_name]
        results = [(chunks[i], float(similarities[i])) for i in top_indices]
        
        return results
    
    def check_consistency(self, backstory: str, book_name: str) -> Dict:
        """Check backstory consistency using RAG."""
        # Retrieve relevant passages
        evidence = self.retrieve_evidence(backstory, book_name, top_k=10)
        
        if not evidence:
            return {'is_consistent': False, 'confidence': 0.3}
        
        # Extract features
        backstory_lower = backstory.lower()
        evidence_text = ' '.join([chunk for chunk, _ in evidence]).lower()
        
        # Similarity scores
        similarities = [score for _, score in evidence]
        max_sim = max(similarities)
        avg_sim = np.mean(similarities)
        top3_sim = np.mean(similarities[:3])
        
        # Keyword extraction
        keywords = re.findall(r'\b[A-Z][a-z]+\b|\b[a-z]{4,}\b', backstory)
        stop_words = {'that', 'this', 'with', 'from', 'have', 'were', 'been'}
        keywords = [w for w in keywords if w.lower() not in stop_words][:10]
        
        keyword_matches = sum(1 for kw in keywords if kw.lower() in evidence_text)
        keyword_ratio = keyword_matches / max(len(keywords), 1)
        
        # Name matching
        names = re.findall(r'\b[A-Z][a-z]+\b', backstory)
        name_matches = sum(1 for name in names if name.lower() in evidence_text)
        name_ratio = name_matches / max(len(names), 1) if names else 0.5
        
        # Contradiction detection
        contradiction_score = 0.0
        
        # Temporal contradictions
        backstory_years = re.findall(r'\b(1[7-9]\d{2}|20\d{2})\b', backstory)
        evidence_years = re.findall(r'\b(1[7-9]\d{2}|20\d{2})\b', evidence_text)
        if backstory_years and evidence_years:
            if not any(y in evidence_years for y in backstory_years):
                contradiction_score += 0.4
        
        # Death/life contradictions
        death_words = ['died', 'death', 'killed', 'dead', 'murdered']
        life_words = ['alive', 'living', 'survived', 'lives']
        if any(w in backstory_lower for w in death_words):
            if any(w in evidence_text for w in life_words):
                contradiction_score += 0.5
        
        # Negation patterns
        if 'never' in backstory_lower:
            action = backstory_lower.split('never')[1].split()[:5]
            if any(w in evidence_text for w in action):
                contradiction_score += 0.3
        
        # Weak evidence penalty
        if max_sim < 0.25:
            contradiction_score += 0.4
        elif max_sim < 0.35:
            contradiction_score += 0.2
        
        if top3_sim < 0.3:
            contradiction_score += 0.2
        
        if keyword_ratio < 0.2:
            contradiction_score += 0.3
        
        # Calculate consistency score
        consistency_score = (
            max_sim * 0.35 +
            top3_sim * 0.25 +
            keyword_ratio * 0.15 +
            name_ratio * 0.15 +
            (1.0 - contradiction_score) * 0.10
        )
        
        threshold = 0.45
        is_consistent = consistency_score > threshold
        
        return {
            'is_consistent': is_consistent,
            'confidence': float(consistency_score),
            'max_similarity': float(max_sim),
            'contradiction_score': float(contradiction_score)
        }
    
    def run(self):
        """Run the complete pipeline."""
        start_time = datetime.now()
        
        # Load novels
        self.load_novels()
        
        # Training phase
        logger.info("\n" + "="*60)
        logger.info("TRAINING PHASE")
        logger.info("="*60)
        
        train_df = pd.read_csv(self.train_csv)
        logger.info(f"\nTraining samples: {len(train_df)}")
        logger.info(f"  - Consistent: {(train_df['label'] == 'consistent').sum()}")
        logger.info(f"  - Contradict: {(train_df['label'] == 'contradict').sum()}")
        
        # Process training data
        logger.info("\nProcessing training data...")
        train_predictions = []
        
        for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Train", disable=not self.verbose):
            result = self.check_consistency(row['content'], row['book_name'])
            pred = 'consistent' if result['is_consistent'] else 'contradict'
            train_predictions.append(pred)
        
        train_df['predicted'] = train_predictions
        
        # Calculate accuracy
        accuracy = accuracy_score(train_df['label'], train_df['predicted'])
        
        logger.info("\n" + "="*60)
        logger.info(f"TRAINING ACCURACY: {accuracy*100:.2f}%")
        logger.info("="*60)
        logger.info("\nClassification Report:")
        logger.info("\n" + classification_report(train_df['label'], train_df['predicted']))
        
        # Save training results
        train_output = self.output_dir / "train_results.csv"
        train_df.to_csv(train_output, index=False)
        logger.info(f"\nTraining results saved: {train_output}")
        
        # Testing phase
        logger.info("\n" + "="*60)
        logger.info("TESTING PHASE")
        logger.info("="*60)
        
        test_df = pd.read_csv(self.test_csv)
        logger.info(f"\nTest samples: {len(test_df)}")
        
        test_predictions = []
        
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Test", disable=not self.verbose):
            result = self.check_consistency(row['content'], row['book_name'])
            label = 1 if result['is_consistent'] else 0
            test_predictions.append(label)
        
        # Create output
        output_df = pd.DataFrame({
            'id': test_df['id'],
            'label': test_predictions
        })
        
        # Save results
        results_path = self.output_dir / "results.csv"
        output_df.to_csv(results_path, index=False)
        
        end_time = datetime.now()
        duration = end_time - start_time
        
        logger.info("\n" + "="*60)
        logger.info("RESULTS")
        logger.info("="*60)
        logger.info(f"\n✓ Test predictions saved: {results_path}")
        logger.info(f"\nPrediction distribution:")
        logger.info(f"  - Consistent (1): {(output_df['label'] == 1).sum()}")
        logger.info(f"  - Contradict (0): {(output_df['label'] == 0).sum()}")
        logger.info(f"\n✓ Training Accuracy: {accuracy*100:.2f}%")
        logger.info(f"✓ Duration: {duration}")
        logger.info("\n" + "="*60)
        
        return results_path, accuracy


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Pathway RAG Pipeline for Backstory Consistency")
    parser.add_argument("--novels-dir", default="data/novels", help="Directory with novels")
    parser.add_argument("--train-csv", default="data/backstories/train.csv", help="Training CSV")
    parser.add_argument("--test-csv", default="data/backstories/test.csv", help="Test CSV")
    parser.add_argument("--output-dir", default="outputs", help="Output directory")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2", help="Embedding model")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = PathwayRAGPipeline(
        novels_dir=args.novels_dir,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        output_dir=args.output_dir,
        embedding_model=args.embedding_model,
        verbose=args.verbose
    )
    
    # Run
    results_path, accuracy = pipeline.run()
    
    logger.info("\n" + "="*60)
    logger.info("PIPELINE COMPLETED")
    logger.info("="*60)
    logger.info(f"\nFinal Training Accuracy: {accuracy*100:.2f}%")
    logger.info(f"Output: {results_path}")
    logger.info("="*60 + "\n")


if __name__ == "__main__":
    main()
