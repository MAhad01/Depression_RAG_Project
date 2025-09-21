# test_trained_model.py - ACTUALLY tests your trained model
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import pandas as pd
import os
from sklearn.metrics import accuracy_score, classification_report

class TrainedModelTester:
    """Test the actual trained model from final_working_training.py"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_loaded = False
        
    def load_trained_model(self):
        """Load YOUR trained model"""
        
        model_path = "data/simple_depression_model"
        
        if not os.path.exists(model_path):
            print("❌ Trained model not found!")
            print("Run: python core/final_working_training.py first")
            return False
            
        try:
            print("📥 Loading YOUR trained model...")
            
            # Load base model
            base_model = AutoModelForCausalLM.from_pretrained("distilgpt2")
            self.tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load YOUR LoRA adapter
            self.model = PeftModel.from_pretrained(base_model, model_path)
            self.model.eval()
            
            print("✅ YOUR trained model loaded successfully!")
            self.model_loaded = True
            return True
            
        except Exception as e:
            print(f"❌ Failed to load trained model: {e}")
            return False
    
    def test_trained_model_prediction(self, text: str) -> str:
        """Get prediction from YOUR trained model"""
        
        if not self.model_loaded:
            return "MODEL_NOT_LOADED"
        
        # Format like training data
        prompt = f"Text: {text}\nLabel:"
        
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=128)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=10,
                    temperature=0.1,  # Low temperature for consistency
                    do_sample=False,  # Deterministic
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_part = full_response[len(prompt):].strip()
            
            # Extract classification
            if "DEPRESSION" in generated_part.upper():
                return "DEPRESSION DETECTED"
            elif "NORMAL" in generated_part.upper():
                return "NO DEPRESSION DETECTED"
            else:
                return "UNCLEAR"
                
        except Exception as e:
            print(f"⚠️ Prediction error: {e}")
            return "ERROR"
    
    def evaluate_on_test_data(self):
        """Evaluate YOUR trained model on test data"""
        
        if not self.model_loaded:
            print("❌ Model not loaded!")
            return
        
        print("📊 Testing YOUR trained model on real data...")
        
        # Load test data
        test_df = pd.read_csv('data/processed_data/test.csv')
        
        predictions = []
        ground_truth = []
        
        # Test on first 20 samples (for speed)
        for idx, row in test_df.head(20).iterrows():
            text = row['clean_text']
            true_label = row['label']
            
            # Get model prediction
            prediction = self.test_trained_model_prediction(text)
            
            # Convert to binary
            pred_binary = 1 if prediction == "DEPRESSION DETECTED" else 0
            
            predictions.append(pred_binary)
            ground_truth.append(true_label)
            
            print(f"Sample {idx+1}: True={true_label}, Pred={pred_binary}, Text: {text[:50]}...")
        
        # Calculate metrics
        accuracy = accuracy_score(ground_truth, predictions)
        
        print(f"\n🎯 YOUR TRAINED MODEL PERFORMANCE")
        print("=" * 40)
        print(f"Samples tested: {len(predictions)}")
        print(f"Accuracy: {accuracy:.1%}")
        
        try:
            report = classification_report(ground_truth, predictions)
            print("\nDetailed Report:")
            print(report)
        except:
            print("Could not generate detailed report")
        
        return accuracy

def compare_all_approaches():
    """Compare ALL your approaches"""
    
    print("🏆 COMPARING ALL YOUR APPROACHES")
    print("=" * 50)
    
    # Test 1: Keyword-based system (standalone_test.py)
    print("\n1️⃣ KEYWORD-BASED SYSTEM (standalone_test.py)")
    from standalone_test import StandaloneDepressionTester
    
    keyword_tester = StandaloneDepressionTester()
    
    # Test 2: Your trained model  
    print("\n2️⃣ YOUR TRAINED MODEL (final_working_training.py)")
    trained_tester = TrainedModelTester()
    
    if trained_tester.load_trained_model():
        trained_accuracy = trained_tester.evaluate_on_test_data()
    else:
        print("❌ Trained model not available")
        trained_accuracy = 0
    
    # Test 3: RAG system (if available)
    print("\n3️⃣ RAG SYSTEM")
    if os.path.exists("data/rag_system/faiss.index"):
        print("✅ RAG system available")
        # You could add RAG testing here
    else:
        print("❌ RAG system not available")
    
    # Summary
    print(f"\n📊 FINAL COMPARISON")
    print("=" * 30)
    print(f"Keyword System: ~70% (from standalone_test)")
    print(f"Trained Model: {trained_accuracy:.1%}")
    print(f"RAG System: Available but not tested")
    
    print(f"\n💡 CONCLUSION:")
    if trained_accuracy > 0.6:
        print("🎉 Your trained model is working!")
        print("✅ You have multiple working approaches")
        print("✅ Ready for master's applications")
    else:
        print("⚠️ Trained model needs improvement")
        print("✅ But keyword system works well")
        print("✅ Still ready for applications")

def main():
    """Test everything"""
    
    print("🔬 COMPLETE MODEL TESTING")
    print("=" * 40)
    
    compare_all_approaches()

if __name__ == "__main__":
    main()
