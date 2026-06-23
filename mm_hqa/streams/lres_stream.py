"""
LRES: Logic Reasoning Enhancement Stream 

Evaluates thesis logical quality using LLM 

Input: Thesis title, abstract, keywords, institution information
Output: 7-dim score vector (or projected 32/64 dim) 

Score dimensions:
1. innovation - Innovation 
2. logic - Logic 
3. methodology - Methodology 
4. completeness - Completeness
5. impact - Impact 
6. vs_average - vs average level 
7. vs_institution - vs institution level 
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import json

logger = logging.getLogger(__name__)


class LRESStream:
    """
    Logic Reasoning Enhancement Stream (LRES) 
    
    Uses Large Language Models (LLM) to perform multi-dimensional logical quality assessment on theses,
    and encodes the assessment results into feature vectors. 
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize LRES Stream 
        
        Args:
            config: Configuration dictionary：
                - llm_api_base: LLM API address
                - llm_model_name: LLM model name 
                - llm_api_key: LLM API key 
                - score_dimensions: List of score dimensions 
                - projection_mode: Projection mode (raw/proj32/proj64)
                - projection_dim: Projection dimension 
        """
        if config is None:
            config = {}
        
        # LLM configuration
        self.llm_api_base = config.get('llm_api_base', 'http://localhost:1234/v1')
        self.llm_model_name = config.get('llm_model_name', 'your-model-name')
        self.llm_api_key = config.get('llm_api_key', 'your-api-key')
        
        # Score dimensions
        self.score_dimensions = config.get('score_dimensions', [
            'innovation', 'logic', 'methodology',
            'completeness', 'impact', 'vs_average', 'vs_institution'
        ])
        self.raw_dim = len(self.score_dimensions)
        
        # Projection configuration 
        self.projection_mode = config.get('projection_mode', 'proj32')
        self.projection_dim = config.get('projection_dim', 32)
        
        # Projection layer (learned during training) 
        self.projection_layer = None
        if self.projection_mode != 'raw':
            self.projection_layer = nn.Sequential(
                nn.Linear(self.raw_dim, self.projection_dim),
                nn.ReLU(),
                nn.LayerNorm(self.projection_dim)
            )
            logger.info(f"Using projection mode: {self.projection_mode}, "
                       f"dimension: {self.raw_dim} → {self.projection_dim}")
        else:
            logger.info(f"Using raw score mode, dimension: {self.raw_dim}")
        
        # Output dimension 
        self.output_dim = self.projection_dim if self.projection_mode != 'raw' else self.raw_dim
    
    def generate_scores(
        self,
        title: str,
        abstract: str,
        keywords: str = "",
        institution: str = ""
    ) -> Dict[str, float]:
        """
        Call LLM to generate thesis scores
        
        Args:
            title: Thesis title 
            abstract: Thesis abstract 
            keywords: Keywords 
            institution: Institution name
        
        Returns:
            Score dictionary {dimension_name: score}
        """
        import requests
        
        # Build prompt 
        prompt = self._build_prompt(title, abstract, keywords, institution)
        
        # Call LLM API 
        try:
            response = requests.post(
                f"{self.llm_api_base}/chat/completions",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.llm_api_key}"
                },
                json={
                    "model": self.llm_model_name,
                    "messages": [
                        {"role": "system", "content": "You are a professional thesis reviewer, skilled at evaluating the quality of graduate theses."},
                        {"role": "user", "content": prompt}
                    ],
                    "temperature": 0.3,
                    "max_tokens": 512
                },
                timeout=60
            )
            response.raise_for_status()
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            # Parse scores 
            scores = self._parse_scores(content)
            return scores
            
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            # Return default scores (middle value)
            return {dim: 5.0 for dim in self.score_dimensions}
    
    def _build_prompt(
        self,
        title: str,
        abstract: str,
        keywords: str,
        institution: str
    ) -> str:
        """
        Build LLM scoring prompt 
        
        Note: Specific prompt details have been simplified, please完善 as needed when using. 
        
        Args:
            title: Thesis title 
            abstract: Thesis abstract 
            keywords: Keywords 
            institution: Institution name
        
        Returns:
            Prompt string 
        """
        prompt = f"""Please evaluate the quality of the following graduate thesis, giving scores from 1-10 on 7 dimensions:
Thesis Title: {title}
Keywords: {keywords}
Institution: {institution}
Abstract:
{abstract}

Please score from the following 7 dimensions (1-10 points):
1. innovation
2. logic
3. methodology
4. completeness
5. impact
6. vs_average
7. vs_institution

Please output in JSON format, like this:
{{"innovation": 7.5, "logic": 8.0, ...}}
"""
        return prompt
    
    def _parse_scores(self, content: str) -> Dict[str, float]:
        """
        Parse scores from LLM output 
        
        Args:
            content: LLM output content 
        
        Returns:
            Score dictionary
        """
        import re
        
        # Try to extract JSON 
        try:
            # Find JSON formatted content 
            json_match = re.search(r'\{[^}]+\}', content)
            if json_match:
                scores = json.loads(json_match.group())
                # Ensure all dimensions have values 
                result = {}
                for dim in self.score_dimensions:
                    if dim in scores:
                        result[dim] = float(scores[dim])
                    else:
                        result[dim] = 5.0
                return result
        except Exception as e:
            logger.warning(f"JSON parsing failed: {e}")
        
        # Fallback: parse line by line 
        result = {dim: 5.0 for dim in self.score_dimensions}
        for line in content.split('\n'):
            for dim in self.score_dimensions:
                if dim in line.lower():
                    # Extract number 
                    num_match = re.search(r'(\d+\.?\d*)', line)
                    if num_match:
                        result[dim] = float(num_match.group(1))
        
        return result
    
    def encode_scores(self, scores: Dict[str, float]) -> np.ndarray:
        """
        Encode score dictionary into vector
        
        Args:
            scores: Score dictionary 
        
        Returns:
            Encoded vector 
        """
        # Extract scores in fixed order 
        score_list = [scores.get(dim, 5.0) for dim in self.score_dimensions]
        score_array = np.array(score_list, dtype=np.float32)
        
        # Normalize to [0, 1] (assuming score range is 1-10) 
        score_array = (score_array - 1.0) / 9.0
        score_array = np.clip(score_array, 0.0, 1.0)
        
        return score_array
    
    def project_scores(self, score_vector: np.ndarray) -> np.ndarray:
        """
        Project raw scores to higher dimension 
        
        Args:
            score_vector: Raw score vector 
        
        Returns:
            Projected vector
        """
        if self.projection_mode == 'raw' or self.projection_layer is None:
            return score_vector
        
        # Convert to tensor
        x = torch.tensor(score_vector, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            projected = self.projection_layer(x)
        
        return projected.squeeze(0).numpy()
    
    def process_single(
        self,
        title: str,
        abstract: str,
        keywords: str = "",
        institution: str = ""
    ) -> np.ndarray:

        # Generate scores 
        scores = self.generate_scores(title, abstract, keywords, institution)
        
        # Encode into vector 
        score_vector = self.encode_scores(scores)
        
        # Project if needed 
        if self.projection_mode != 'raw':
            score_vector = self.project_scores(score_vector)
        
        return score_vector
    
    def load_scores_from_file(self, file_path: str) -> np.ndarray:
        """
        Load pre-computed scores from file 
        
        Args:
            file_path: Score file path (.npy)
        
        Returns:
            Score vector 
        """
        score_vector = np.load(file_path).astype(np.float32)
        
        # If raw scores, normalize 
        if score_vector.shape[0] == self.raw_dim and self.projection_mode == 'raw':
            score_vector = (score_vector - 1.0) / 9.0
            score_vector = np.clip(score_vector, 0.0, 1.0)
        
        return score_vector
    
    def get_output_dim(self) -> int:

        return self.output_dim
    
    def get_projection_layer(self) -> Optional[nn.Module]:
 
        return self.projection_layer
