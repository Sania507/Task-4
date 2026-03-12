# Task-4"""
Sentiment Analysis on Textual Data (Tweets, Reviews, etc.)
Uses multiple NLP techniques: VADER, TextBlob, and Transformers
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import re
import warnings
warnings.filterwarnings('ignore')


# ==================== VADER Sentiment Analysis ====================
from nltk.sentiment import SentimentIntensityAnalyzer
import nltk

# Download required NLTK data
try:
    nltk.data.find('sentiment/vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')


class VADERSentimentAnalyzer:
    """
    VADER (Valence Aware Dictionary and sEntiment Reasoner)
    - Great for social media text (tweets, reviews)
    - Handles emojis and slang well
    - Returns compound score (-1 to 1)
    """
    
    def __init__(self):
        self.sia = SentimentIntensityAnalyzer()
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment using VADER
        Returns: dict with neg, neu, pos, compound scores
        """
        scores = self.sia.polarity_scores(text)
        return {
            'text': text,
            'negative': round(scores['neg'], 4),
            'neutral': round(scores['neu'], 4),
            'positive': round(scores['pos'], 4),
            'compound': round(scores['compound'], 4),
            'sentiment': self._classify_sentiment(scores['compound'])
        }
    
    @staticmethod
    def _classify_sentiment(compound_score: float) -> str:
        """Classify sentiment based on compound score"""
        if compound_score >= 0.05:
            return 'POSITIVE'
        elif compound_score <= -0.05:
            return 'NEGATIVE'
        else:
            return 'NEUTRAL'
    
    def analyze_batch(self, texts: List[str]) -> pd.DataFrame:
        """Analyze multiple texts and return DataFrame"""
        results = [self.analyze(text) for text in texts]
        return pd.DataFrame(results)


# ==================== TextBlob Sentiment Analysis ====================
from textblob import TextBlob


class TextBlobSentimentAnalyzer:
    """
    TextBlob Sentiment Analysis
    - Simple and fast
    - Returns polarity (-1 to 1) and subjectivity (0 to 1)
    - Good for quick analysis
    """
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment using TextBlob
        Polarity: -1 (negative) to 1 (positive)
        Subjectivity: 0 (objective) to 1 (subjective)
        """
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        subjectivity = blob.sentiment.subjectivity
        
        return {
            'text': text,
            'polarity': round(polarity, 4),
            'subjectivity': round(subjectivity, 4),
            'sentiment': self._classify_sentiment(polarity),
            'objectivity_level': 'High' if subjectivity < 0.5 else 'Low'
        }
    
    @staticmethod
    def _classify_sentiment(polarity: float) -> str:
        """Classify sentiment based on polarity"""
        if polarity > 0.1:
            return 'POSITIVE'
        elif polarity < -0.1:
            return 'NEGATIVE'
        else:
            return 'NEUTRAL'
    
    def analyze_batch(self, texts: List[str]) -> pd.DataFrame:
        """Analyze multiple texts and return DataFrame"""
        results = [self.analyze(text) for text in texts]
        return pd.DataFrame(results)


# ==================== Transformer-based Sentiment Analysis ====================
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers library not installed. Install with: pip install transformers torch")


class TransformerSentimentAnalyzer:
    """
    Uses pre-trained transformer models (DistilBERT)
    - More accurate and context-aware
    - Slower but better performance
    - Requires: pip install transformers torch
    """
    
    def __init__(self, model_name: str = "distilbert-base-uncased-finetuned-sst-2-english"):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required. Install with: pip install transformers torch")
        self.classifier = pipeline("sentiment-analysis", model=model_name)
    
    def analyze(self, text: str) -> Dict:
        """
        Analyze sentiment using transformer model
        """
        # Truncate long texts
        text_truncated = text[:512]
        result = self.classifier(text_truncated)[0]
        
        return {
            'text': text,
            'sentiment': result['label'],
            'confidence': round(result['score'], 4)
        }
    
    def analyze_batch(self, texts: List[str], batch_size: int = 32) -> pd.DataFrame:
        """Analyze multiple texts efficiently"""
        results = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            for text in batch:
                results.append(self.analyze(text))
        return pd.DataFrame(results)


# ==================== Text Preprocessing ====================
class TextPreprocessor:
    """Preprocess text data for better sentiment analysis"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters but keep emojis for VADER
        text = re.sub(r'[^a-zA-Z0-9\s\!\?\.\,\'\"\-\😀-\😿]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    @staticmethod
    def remove_stopwords(text: str) -> str:
        """Remove common stopwords"""
        try:
            from nltk.corpus import stopwords
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        
        from nltk.corpus import stopwords
        stop_words = set(stopwords.words('english'))
        words = text.split()
        filtered_words = [word for word in words if word.lower() not in stop_words]
        return ' '.join(filtered_words)


# ==================== Comparative Analysis ====================
class SentimentAnalysisComparison:
    """Compare different sentiment analysis methods"""
    
    def __init__(self):
        self.vader = VADERSentimentAnalyzer()
        self.textblob = TextBlobSentimentAnalyzer()
        self.transformer = TransformerSentimentAnalyzer() if TRANSFORMERS_AVAILABLE else None
        self.preprocessor = TextPreprocessor()
    
    def analyze_text(self, text: str, preprocess: bool = True) -> Dict:
        """
        Analyze text using all available methods
        """
        if preprocess:
            text = self.preprocessor.clean_text(text)
        
        results = {
            'original_text': text,
            'vader': self.vader.analyze(text),
        }
        
        results['textblob'] = self.textblob.analyze(text)
        
        if self.transformer:
            results['transformer'] = self.transformer.analyze(text)
        
        return results
    
    def analyze_batch(self, texts: List[str], preprocess: bool = True) -> pd.DataFrame:
        """Analyze multiple texts and compare results"""
        all_results = []
        
        for text in texts:
            if preprocess:
                text = self.preprocessor.clean_text(text)
            
            vader_result = self.vader.analyze(text)
            textblob_result = self.textblob.analyze(text)
            
            combined = {
                'text': text,
                'vader_sentiment': vader_result['sentiment'],
                'vader_compound': vader_result['compound'],
                'textblob_sentiment': textblob_result['sentiment'],
                'textblob_polarity': textblob_result['polarity'],
            }
            
            if self.transformer:
                transformer_result = self.transformer.analyze(text)
                combined['transformer_sentiment'] = transformer_result['sentiment']
                combined['transformer_confidence'] = transformer_result['confidence']
            
            all_results.append(combined)
        
        return pd.DataFrame(all_results)


# ==================== Example Usage ====================
if __name__ == "__main__":
    
    # Sample data
    sample_texts = [
        "I absolutely love this product! Best purchase ever!",
        "This is the worst experience I've had. Terrible service!",
        "The item arrived on time and works as described.",
        "I'm not sure about this. It's okay but could be better.",
        "Amazing! Highly recommend to everyone! 😍",
        "Disappointed with the quality. Money wasted.",
    ]
    
    print("=" * 80)
    print("SENTIMENT ANALYSIS DEMONSTRATION")
    print("=" * 80)
    
    # 1. VADER Analysis
    print("\n1. VADER SENTIMENT ANALYSIS")
    print("-" * 80)
    vader_analyzer = VADERSentimentAnalyzer()
    vader_results = vader_analyzer.analyze_batch(sample_texts)
    print(vader_results.to_string())
    
    # 2. TextBlob Analysis
    print("\n\n2. TEXTBLOB SENTIMENT ANALYSIS")
    print("-" * 80)
    textblob_analyzer = TextBlobSentimentAnalyzer()
    textblob_results = textblob_analyzer.analyze_batch(sample_texts)
    print(textblob_results.to_string())
    
    # 3. Comparative Analysis
    print("\n\n3. COMPARATIVE ANALYSIS (All Methods)")
    print("-" * 80)
    comparator = SentimentAnalysisComparison()
    comparison_results = comparator.analyze_batch(sample_texts, preprocess=True)
    print(comparison_results.to_string())
    
    # 4. Single text detailed analysis
    print("\n\n4. DETAILED ANALYSIS - Single Text")
    print("-" * 80)
    test_text = "I absolutely love this product! Best purchase ever!"
    detailed = comparator.analyze_text(test_text, preprocess=False)
    
    print(f"Text: {detailed['original_text']}")
    print(f"\nVADER Results:")
    for key, value in detailed['vader'].items():
        print(f"  {key}: {value}")
    
    print(f"\nTextBlob Results:")
    for key, value in detailed['textblob'].items():
        print(f"  {key}: {value}")
    
    if 'transformer' in detailed:
        print(f"\nTransformer Results:")
        for key, value in detailed['transformer'].items():
            print(f"  {key}: {value}")
    
    print("\n" + "=" * 80)
