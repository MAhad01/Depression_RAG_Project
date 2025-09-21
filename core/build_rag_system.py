# build_rag_system.py - FIXED VERSION
import os
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from typing import List, Dict, Tuple
import json

class FreeRAGSystem:
    """Completely free RAG system using local embeddings and FAISS - FIXED"""
    
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        """Initialize RAG system with free embedding model"""
        print(f"🤖 Loading embedding model: {embedding_model_name}")
        
        # Load free embedding model (no API key needed)
        self.embedder = SentenceTransformer(embedding_model_name)
        print(f"✅ Model loaded. Embedding dimension: {self.embedder.get_sentence_embedding_dimension()}")
        
        self.index = None
        self.documents = []
        self.metadata = []
        self.embedding_dim = self.embedder.get_sentence_embedding_dimension()
        
    def build_knowledge_base(self, papers_file: str):
        """Build vector database from psychology papers"""
        
        print("📚 Building knowledge base from psychology papers...")
        
        if not os.path.exists(papers_file):
            print("⚠️ Papers file not found. Creating sample knowledge base...")
            self._create_sample_knowledge_base()
            return
        
        # Load processed papers
        papers_df = pd.read_csv(papers_file)
        
        documents = []
        metadata = []
        
        for idx, row in papers_df.iterrows():
            content = str(row.get('content', '')).strip()
            
            if len(content) > 50:  # Only keep substantial content
                documents.append(content)
                metadata.append({
                    'source': row.get('source', 'unknown'),
                    'title': row.get('title', f'Document {idx}'),
                    'chunk_id': row.get('chunk_id', 0),
                    'doc_id': idx
                })
        
        print(f"📄 Processing {len(documents)} documents...")
        
        # Generate embeddings (completely free, runs locally)
        print("🔄 Generating embeddings...")
        embeddings = self.embedder.encode(
            documents, 
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )
        
        # Build FAISS index (free vector database)
        print("🗃️ Building FAISS index...")
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings.astype('float32'))
        
        self.documents = documents
        self.metadata = metadata
        
        print(f"✅ Knowledge base built with {len(documents)} documents")
        
        # Save the index and metadata
        self.save_index("rag_system")
        
    def _create_sample_knowledge_base(self):
        """Create sample psychology knowledge base"""
        
        sample_documents = [
            "Depression is a common mental health disorder characterized by persistent sadness, loss of interest or pleasure in activities, and various physical and cognitive symptoms.",
            "Social media text analysis has become a valuable tool for mental health research. Studies indicate that individuals with depression often exhibit specific language patterns.",
            "Machine learning approaches to depression detection typically utilize features such as sentiment polarity, emotional valence, and linguistic style markers.",
            "Cognitive behavioral therapy principles suggest that depression involves negative thought patterns and cognitive distortions reflected in language use.",
            "The Patient Health Questionnaire-9 (PHQ-9) is a widely used clinical tool for assessing depression severity in clinical practice."
        ]
        
        print(f"📝 Created sample knowledge base with {len(sample_documents)} documents")
        
        # Generate embeddings
        embeddings = self.embedder.encode(
            sample_documents, 
            normalize_embeddings=True,
            show_progress_bar=True
        )
        
        # Build index
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings.astype('float32'))
        
        self.documents = sample_documents
        self.metadata = [
            {'source': 'sample', 'title': f'Psychology Sample {i}', 'doc_id': i} 
            for i in range(len(sample_documents))
        ]
        
        print("✅ Sample knowledge base created")
        self.save_index("rag_system")
        
    def retrieve_relevant_docs(self, query: str, k: int = 3) -> List[Dict]:
        """FIXED: Retrieve relevant documents for a query"""
        
        if self.index is None:
            raise ValueError("Knowledge base not built. Run build_knowledge_base() first.")
        
        # Encode query
        query_embedding = self.embedder.encode([query], normalize_embeddings=True)
        
        # Search in FAISS index
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        # Format results - FIXED: Proper array handling
        results = []
        for i in range(len(indices[0])):  # Iterate by position
            idx = int(indices[0][i])      # Convert to Python int
            score = float(scores[0][i])   # Convert to Python float
            
            # Proper bounds checking with integers
            if 0 <= idx < len(self.documents):
                results.append({
                    'content': self.documents[idx],
                    'metadata': self.metadata[idx] if idx < len(self.metadata) else {'source': 'unknown'},
                    'relevance_score': score,
                    'rank': i + 1
                })
        
        return results
        
    def save_index(self, save_path: str):
        """Save FAISS index and metadata"""
        
        os.makedirs(save_path, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{save_path}/faiss.index")
        
        # Save documents and metadata
        with open(f"{save_path}/documents.pkl", 'wb') as f:
            pickle.dump(self.documents, f)
            
        with open(f"{save_path}/metadata.pkl", 'wb') as f:
            pickle.dump(self.metadata, f)
            
        # Save configuration
        config = {
            'embedding_model': 'all-MiniLM-L6-v2',
            'embedding_dim': self.embedding_dim,
            'num_documents': len(self.documents)
        }
        
        with open(f"{save_path}/config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"💾 RAG system saved to {save_path}/")
        
    def load_index(self, load_path: str):
        """Load saved FAISS index and metadata"""
        
        # Load FAISS index
        self.index = faiss.read_index(f"{load_path}/faiss.index")
        
        # Load documents and metadata
        with open(f"{load_path}/documents.pkl", 'rb') as f:
            self.documents = pickle.load(f)
            
        with open(f"{load_path}/metadata.pkl", 'rb') as f:
            self.metadata = pickle.load(f)
            
        print(f"✅ RAG system loaded from {load_path}/")

def test_rag_system():
    """Test the RAG system with sample queries - FIXED"""
    
    print("🧪 Testing RAG system...")
    
    # Initialize RAG system
    rag = FreeRAGSystem(embedding_model_name="all-MiniLM-L6-v2")
    
    # Build knowledge base
    rag.build_knowledge_base("data/processed_data/psychology_chunks.csv")
    
    # Test queries
    test_queries = [
        "What are the symptoms of depression?",
        "How can machine learning detect depression from text?",
        "What language patterns are associated with mental health issues?"
    ]
    
    for query in test_queries:
        print(f"\n🔍 Query: {query}")
        try:
            results = rag.retrieve_relevant_docs(query, k=2)
            
            for i, result in enumerate(results):
                print(f"  [{i+1}] Score: {result['relevance_score']:.3f}")
                print(f"      Content: {result['content'][:100]}...")
                print(f"      Source: {result['metadata']['source']}")
        except Exception as e:
            print(f"❌ Query failed: {e}")
    
    print("\n✅ RAG system test completed!")
    return rag

if __name__ == "__main__":
    rag_system = test_rag_system()
