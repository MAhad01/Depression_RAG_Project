import pandas as pd
import numpy as np
import re
import os
from sklearn.model_selection import train_test_split
from typing import List, Dict, Tuple

def clean_reddit_text(text: str) -> str:
    """Clean Reddit text data"""
    if pd.isna(text):
        return ""
    
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
    
    # Remove Reddit-specific patterns
    text = re.sub(r'u/[a-zA-Z0-9_]+', '', text)  # Remove usernames
    text = re.sub(r'r/[a-zA-Z0-9_]+', '', text)  # Remove subreddit mentions
    text = re.sub(r'\[removed\]', '', text)      # Remove [removed]
    text = re.sub(r'\[deleted\]', '', text)      # Remove [deleted]
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove very short texts
    if len(text) < 10:
        return ""
    
    return text

def create_balanced_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Create a balanced dataset for training"""
    
    print(f"Original dataset shape: {df.shape}")
    
    # Clean text
    df['clean_text'] = df['text'].apply(clean_reddit_text)
    
    # Remove empty texts
    df = df[df['clean_text'] != ""].reset_index(drop=True)
    
    print(f"After cleaning: {df.shape}")
    
    # Balance classes
    class_counts = df['label'].value_counts()
    print(f"Class distribution:\n{class_counts}")
    
    # Get minimum class size for balancing
    min_class_size = min(class_counts)
    
    balanced_dfs = []
    for label in df['label'].unique():
        class_df = df[df['label'] == label]
        sampled_df = class_df.sample(n=min(len(class_df), min_class_size * 2), 
                                     random_state=42)
        balanced_dfs.append(sampled_df)
    
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Balanced dataset shape: {balanced_df.shape}")
    print(f"Final class distribution:\n{balanced_df['label'].value_counts()}")
    
    return balanced_df

def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train/val/test"""
    
    # Stratified split
    train_df, temp_df = train_test_split(
        df, 
        test_size=0.3, 
        random_state=42, 
        stratify=df['label']
    )
    
    val_df, test_df = train_test_split(
        temp_df, 
        test_size=0.5, 
        random_state=42, 
        stratify=temp_df['label']
    )
    
    print(f"Train set: {train_df.shape}")
    print(f"Validation set: {val_df.shape}")
    print(f"Test set: {test_df.shape}")
    
    return train_df, val_df, test_df

def preprocess_psychology_papers(papers_file: str) -> List[Dict]:
    """Preprocess psychology papers for RAG"""
    
    if not os.path.exists(papers_file):
        print(f"⚠️ Papers file not found: {papers_file}")
        print("Creating sample psychology content...")
        
        # Create sample psychology content
        sample_papers = [
            {
                'content': "Depression is characterized by persistent sadness, loss of interest, and cognitive impairments. Linguistic markers include increased use of first-person pronouns, negative emotion words, and absolutist language.",
                'source': 'psychology_sample',
                'title': 'Linguistic markers of depression'
            },
            {
                'content': "Natural language processing approaches to depression detection typically use features such as sentiment analysis, emotion recognition, and linguistic style analysis. Machine learning models can achieve high accuracy in identifying depression from text.",
                'source': 'psychology_sample', 
                'title': 'NLP for depression detection'
            },
            {
                'content': "Social media text analysis reveals that individuals with depression use more negative emotion words, show increased self-focus, and demonstrate cognitive distortions in their language patterns.",
                'source': 'psychology_sample',
                'title': 'Social media and depression'
            }
        ]
        
        return sample_papers
    
    try:
        papers_df = pd.read_csv(papers_file)
        
        processed_papers = []
        for _, row in papers_df.iterrows():
            
            content = str(row.get('content', ''))
            
            # Clean and chunk the content
            chunks = chunk_text(content, chunk_size=500, overlap=50)
            
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) > 50:  # Only keep substantial chunks
                    processed_papers.append({
                        'content': chunk.strip(),
                        'source': row.get('source', 'unknown'),
                        'title': row.get('title', f'Paper {i}'),
                        'chunk_id': i
                    })
        
        print(f"📚 Processed {len(processed_papers)} paper chunks")
        return processed_papers
        
    except Exception as e:
        print(f"⚠️ Error processing papers: {e}")
        return []

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks"""
    
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at sentence boundaries
        if end < len(text):
            last_period = chunk.rfind('.')
            last_space = chunk.rfind(' ')
            
            if last_period > chunk_size * 0.7:
                chunk = chunk[:last_period + 1]
            elif last_space > chunk_size * 0.7:
                chunk = chunk[:last_space]
        
        chunks.append(chunk)
        start = end - overlap
        
        if end >= len(text):
            break
    
    return chunks

def main():
    """Main preprocessing pipeline"""
    
    print("🔧 Starting data preprocessing...")
    
    # Create directories
    os.makedirs("processed_data", exist_ok=True)
    
    # Load sample data (replace with your actual dataset)
    sample_data = {
        'text': [
            "I've been feeling really down lately and can't shake this sadness",
            "Having trouble sleeping and no motivation for anything", 
            "Everything feels pointless and I'm losing interest in things I used to love",
            "Just had a great day with friends, feeling much better",
            "Excited about my new job opportunity",
            "Looking forward to the weekend activities",
            "I feel hopeless and nothing seems to matter anymore",
            "Can't concentrate on work, feeling overwhelmed",
            "Had an amazing vacation, so refreshed and happy",
            "Planning exciting projects for next month"
        ] * 100,  # Multiply to create larger sample
        'label': [1, 1, 1, 0, 0, 0, 1, 1, 0, 0] * 100  # 1 = depression, 0 = not depression
    }
    
    df = pd.DataFrame(sample_data)
    print("📊 Created sample dataset (replace with your actual data)")
    
    # Preprocess Reddit data
    balanced_df = create_balanced_dataset(df)
    
    # Split dataset
    train_df, val_df, test_df = split_dataset(balanced_df)
    
    # Save splits
    train_df.to_csv("processed_data/train.csv", index=False)
    val_df.to_csv("processed_data/val.csv", index=False)
    test_df.to_csv("processed_data/test.csv", index=False)
    
    print("💾 Saved train/val/test splits")
    
    # Process psychology papers
    papers = preprocess_psychology_papers("psychology_papers/free_papers.csv")
    
    # Save processed papers
    papers_df = pd.DataFrame(papers)
    papers_df.to_csv("processed_data/psychology_chunks.csv", index=False)
    
    print("💾 Saved psychology paper chunks")
    print("\n✅ Data preprocessing completed!")
    print("\nFiles created:")
    print("- processed_data/train.csv")
    print("- processed_data/val.csv") 
    print("- processed_data/test.csv")
    print("- processed_data/psychology_chunks.csv")
    print("\nNext: Run the RAG system setup script")

if __name__ == "__main__":
    main()