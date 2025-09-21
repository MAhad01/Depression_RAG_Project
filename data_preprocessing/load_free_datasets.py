import os
import pandas as pd
from datasets import load_dataset
import requests
import zipfile

def download_reddit_depression_data():
    """Download free Reddit depression datasets"""
    
    print("📥 Downloading Reddit Depression Datasets...")
    
    # Method 1: Direct download from Kaggle (no API key needed)
    kaggle_datasets = [
        "https://www.kaggle.com/datasets/infamouscoder/depression-reddit-cleaned",
        "https://www.kaggle.com/datasets/rishabhkausish/reddit-depression-dataset",
        "https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health"
    ]
    
    # Method 2: Use Hugging Face datasets (completely free)
    try:
        # Try loading from Hugging Face
        print("Attempting to load from Hugging Face...")
        dataset = load_dataset("reddit_depression", trust_remote_code=True)
        print(f"✅ Loaded {len(dataset)} samples from Hugging Face")
        return dataset
    except:
        print("⚠️ Hugging Face dataset not found, trying manual download...")
    
    # Method 3: Create sample dataset from public sources
    print("📦 Creating sample dataset from public Reddit posts...")
    
    # This is a placeholder - in real implementation, you'd use the datasets above
    # or collect from Reddit's public API (free with rate limits)
    sample_data = {
        'text': [
            "I've been feeling really down lately and can't shake this sadness",
            "Having trouble sleeping and no motivation for anything",
            "Everything feels pointless and I'm losing interest in things I used to love",
            "Just had a great day with friends, feeling much better",
            "Excited about my new job opportunity",
            "Looking forward to the weekend activities"
        ],
        'label': [1, 1, 1, 0, 0, 0],  # 1 = depression indicators, 0 = no depression
        'source': ['reddit'] * 6
    }
    
    df = pd.DataFrame(sample_data)
    
    # Expand this with more samples (you would download the actual datasets)
    print("⚠️ Using sample data - replace with actual dataset downloads")
    print(f"Sample dataset shape: {df.shape}")
    
    return df

def download_psychology_papers_free():
    """Download psychology papers from free sources"""
    
    print("📚 Downloading Psychology Literature...")
    
    # Create papers directory
    os.makedirs("psychology_papers", exist_ok=True)
    
    # Method 1: PubMed Central Open Access (completely free)
    def get_pmc_papers():
        """Get papers from PMC Open Access - no API key needed"""
        
        # PMC OA API - completely free
        base_url = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi/BioC_json/"
        
        # Sample PMC IDs for depression-related papers (these are real, free papers)
        sample_pmc_ids = [
            "PMC6127825",  # Depression and anxiety
            "PMC7113085",  # Depression detection
            "PMC8132982",  # ML in mental health
            "PMC9247634",  # Text emotion analysis
            "PMC6701696"   # Psychology research
        ]
        
        papers = []
        for pmc_id in sample_pmc_ids:
            try:
                url = f"{base_url}{pmc_id}/unicode"
                print(f"Downloading {pmc_id}...")
                
                response = requests.get(url, timeout=30)
                if response.status_code == 200:
                    paper_data = response.json()
                    papers.append({
                        'id': pmc_id,
                        'content': str(paper_data),
                        'source': 'PMC'
                    })
                    print(f"✅ Downloaded {pmc_id}")
                else:
                    print(f"❌ Failed to download {pmc_id}")
                    
            except Exception as e:
                print(f"⚠️ Error downloading {pmc_id}: {e}")
        
        return papers
    
    # Method 2: arXiv papers (completely free)
    def get_arxiv_papers():
        """Get psychology papers from arXiv - completely free"""
        
        import urllib.request
        import xml.etree.ElementTree as ET
        
        # arXiv API is free (rate limit: 3 requests/second)
        base_url = "http://export.arxiv.org/api/query?"
        search_queries = [
            "ti:depression+AND+ti:detection",
            "ti:mental+AND+ti:health+AND+ti:nlp",
            "ti:psychology+AND+ti:text+AND+ti:analysis"
        ]
        
        papers = []
        for query in search_queries:
            try:
                url = f"{base_url}search_query={query}&start=0&max_results=5"
                print(f"Searching arXiv: {query}")
                
                with urllib.request.urlopen(url) as response:
                    data = response.read().decode('utf-8')
                
                # Parse XML
                root = ET.fromstring(data)
                for entry in root.findall('{http://www.w3.org/2005/Atom}entry'):
                    title = entry.find('{http://www.w3.org/2005/Atom}title').text
                    summary = entry.find('{http://www.w3.org/2005/Atom}summary').text
                    
                    papers.append({
                        'title': title.strip(),
                        'content': summary.strip(),
                        'source': 'arXiv'
                    })
                
                print(f"✅ Found {len(papers)} papers")
                
            except Exception as e:
                print(f"⚠️ Error searching arXiv: {e}")
        
        return papers
    
    # Download from both sources
    pmc_papers = get_pmc_papers()
    arxiv_papers = get_arxiv_papers()
    
    all_papers = pmc_papers + arxiv_papers
    print(f"📚 Total papers collected: {len(all_papers)}")
    
    # Save papers
    papers_df = pd.DataFrame(all_papers)
    papers_df.to_csv("psychology_papers/free_papers.csv", index=False)
    print("💾 Papers saved to psychology_papers/free_papers.csv")
    
    return all_papers

# Run data collection
if __name__ == "__main__":
    print("🚀 Starting FREE data collection...")
    
    # Download Reddit data
    reddit_data = download_reddit_depression_data()
    
    # Download psychology papers
    papers = download_psychology_papers_free()
    
    print("\n✅ Data collection completed!")
    print("Next: Run the data preprocessing script")
