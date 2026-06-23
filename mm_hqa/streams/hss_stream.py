"""
HSS: Hierarchical Semantic Stream

Extracts semantic features from thesis text

Input: Full thesis in Markdown format 
Output: 768-dim feature vector 

Processing pipeline:
1. Parse thesis structure (title, abstract, body, conclusion) 
2. Extract innovation queries 
3. Select key paragraphs (Top-k selection)
4. Encode paragraphs with Sentence-BERT 
5. Fuse long text information with Longformer
"""
import os
import re
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class HSSStream:
    """
    Hierarchical Semantic Stream (HSS) 
    
    Extracts hierarchical semantic features from thesis text, combining Sentence-BERT and Longformer
    to capture core semantic information of the thesis. 
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize HSS Stream 
        
        Args:
            config: Configuration dictionary 
                - sentence_bert_model: Sentence-BERT model name 
                - longformer_model: Longformer model name 
                - max_top_k: Number of key paragraphs 
                - max_tokens: Longformer max tokens 
        """
        if config is None:
            config = {}
        
        self.sentence_bert_model_name = config.get(
            'sentence_bert_model',
            'sentence-transformers/all-MiniLM-L6-v2'
        )
        self.longformer_model_name = config.get(
            'longformer_model',
            'allenai/longformer-base-4096'
        )
        self.max_top_k = config.get('max_top_k', 10)
        self.max_tokens = config.get('max_tokens', 4096)
        
        # Models (lazy loading) 
        self._sentence_bert = None
        self._longformer_tokenizer = None
        self._longformer_model = None
        
        # Output dimension 
        self.output_dim = 768
        logger.info(f"HSS Stream initialized, output dimension: {self.output_dim}")
    
    def _load_models(self):
        """
        Lazy load models
        """
        if self._sentence_bert is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading Sentence-BERT: {self.sentence_bert_model_name}")
            self._sentence_bert = SentenceTransformer(self.sentence_bert_model_name)
        
        if self._longformer_tokenizer is None:
            from transformers import AutoTokenizer, AutoModel
            logger.info(f"Loading Longformer: {self.longformer_model_name}")
            self._longformer_tokenizer = AutoTokenizer.from_pretrained(self.longformer_model_name)
            self._longformer_model = AutoModel.from_pretrained(self.longformer_model_name)
            self._longformer_model.eval()
    
    def parse_structure(self, md_content: str) -> Dict[str, str]:
        """
        Parse Markdown thesis structure 
        
        Args:
            md_content: Thesis content in Markdown format 
        
        Returns:
            Structured thesis content dictionary 
        """
        lines = md_content.split('\n')
        
        structure = {
            'title': '',
            'abstract': '',
            'keywords': '',
            'body_paragraphs': [],
            'conclusion': ''
        }
        
        # Extract title (first line starting with #) 
        for line in lines:
            if line.startswith('# '):
                structure['title'] = line[2:].strip()
                break
        
        # Extract abstract 
        in_abstract = False
        abstract_lines = []
        for line in lines:
            if re.match(r'^##?\s*(摘要|Abstract)', line, re.IGNORECASE):
                in_abstract = True
                continue
            if in_abstract:
                if line.startswith('#'):
                    break
                if line.strip():
                    abstract_lines.append(line.strip())
        structure['abstract'] = ' '.join(abstract_lines)
        
        # Extract keywords 
        for line in lines:
            if re.match(r'^.*关键词.*[:：]', line):
                structure['keywords'] = re.sub(r'^.*关键词.*[:：]\s*', '', line).strip()
                break
        
        # Extract body paragraphs 
        body_sections = []
        in_body = False
        current_section = []
        
        for line in lines:
            # Skip abstract and conclusion sections 
            if re.match(r'^##?\s*(摘要|Abstract)', line, re.IGNORECASE):
                in_body = False
                continue
            if re.match(r'^##?\s*(结论|Conclusion|参考文献|References)', line, re.IGNORECASE):
                if current_section:
                    body_sections.append('\n'.join(current_section))
                    current_section = []
                in_body = False
                continue
            
            # Body sections 
            if re.match(r'^##?\s*(引言|Introduction|方法|Method|实验|Experiment|结果|Result|讨论|Discussion)', line, re.IGNORECASE):
                if current_section:
                    body_sections.append('\n'.join(current_section))
                    current_section = []
                in_body = True
                continue
            
            if in_body and line.strip():
                current_section.append(line.strip())
        
        if current_section:
            body_sections.append('\n'.join(current_section))
        
        # Split sections into paragraphs 
        all_paragraphs = []
        for section in body_sections:
            paragraphs = re.split(r'\n\s*\n', section)
            for p in paragraphs:
                p = p.strip()
                if len(p) > 50:  # Filter short paragraphs 
                    all_paragraphs.append(p)
        
        structure['body_paragraphs'] = all_paragraphs
        
        # Extract conclusion 
        in_conclusion = False
        conclusion_lines = []
        for line in lines:
            if re.match(r'^##?\s*(结论|Conclusion)', line, re.IGNORECASE):
                in_conclusion = True
                continue
            if in_conclusion:
                if line.startswith('#') or re.match(r'^##?\s*(参考文献|References)', line, re.IGNORECASE):
                    break
                if line.strip():
                    conclusion_lines.append(line.strip())
        structure['conclusion'] = ' '.join(conclusion_lines)
        
        return structure
    
    def extract_innovation_queries(self, structure: Dict[str, str]) -> List[str]:
        """
        Extract innovation queries (for matching key paragraphs) 
        
        Args:
            structure: Structured thesis content 
        
        Returns:
            List of queries 
        """
        queries = []
        
        # Extract from title 
        if structure['title']:
            queries.append(structure['title'])
        
        # Extract key sentences from abstract 
        if structure['abstract']:
            sentences = re.split(r'[。！？.!?]', structure['abstract'])
            # Take sentences containing keywords like innovation, contribution, propose, etc. 
            for sent in sentences:
                if any(kw in sent for kw in ['创新', '贡献', '提出', 'novel', 'propose', 'innovation', 'contribution']):
                    if len(sent) > 10:
                        queries.append(sent.strip())
        
        # Extract from conclusion 
        if structure['conclusion']:
            sentences = re.split(r'[。！？.!?]', structure['conclusion'])
            for sent in sentences:
                if any(kw in sent for kw in ['创新', '贡献', '提出', 'novel', 'propose', 'innovation', 'contribution']):
                    if len(sent) > 10:
                        queries.append(sent.strip())
        
        # If none found, use abstract as query 
        if not queries and structure['abstract']:
            queries.append(structure['abstract'][:200])
        
        return queries[:5]  # Max 5 queries 
    
    def select_key_paragraphs(
        self,
        paragraphs: List[str],
        queries: List[str],
        max_top_k: int = 10
    ) -> List[str]:
        """
        Select key paragraphs (based on similarity with innovation queries) 
        
        Args:
            paragraphs: All paragraphs 
            queries: List of innovation queries 
            max_top_k: Maximum number to select 
        
        Returns:
            List of key paragraphs 
        """
        if not paragraphs or not queries:
            return paragraphs[:max_top_k]
        
        self._load_models()
        
        # Encode paragraphs and queries 
        para_embeddings = self._sentence_bert.encode(
            paragraphs, convert_to_tensor=True, show_progress_bar=False
        )
        query_embeddings = self._sentence_bert.encode(
            queries, convert_to_tensor=True, show_progress_bar=False
        )
        
        # Compute similarity
        from sentence_transformers import util
        cosine_scores = util.cos_sim(query_embeddings, para_embeddings)
        
        # Average of highest similarity for each query 
        avg_scores = cosine_scores.mean(dim=0)
        
        # Select Top-k 
        top_k = min(max_top_k, len(paragraphs))
        top_indices = torch.topk(avg_scores, top_k).indices.cpu().numpy()
        
        # Sort by original order 
        top_indices = sorted(top_indices)
        key_paragraphs = [paragraphs[i] for i in top_indices]
        
        return key_paragraphs
    
    def encode_with_sentence_bert(self, texts: List[str]) -> np.ndarray:
        """
        Encode text with Sentence-BERT 
        
        Args:
            texts: List of texts 
        
        Returns:
            Encoding matrix (n_texts, 768)
        """
        self._load_models()
        
        embeddings = self._sentence_bert.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        return embeddings
    
    def encode_with_longformer(self, text: str) -> np.ndarray:
        """
        Encode long text with Longformer
        
        Args:
            text: Long text 
        
        Returns:
            CLS token vector (768,)
        """
        self._load_models()
        
        # Encode
        inputs = self._longformer_tokenizer(
            text,
            max_length=self.max_tokens,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        with torch.no_grad():
            outputs = self._longformer_model(**inputs)
            # Use CLS token representation
            cls_embedding = outputs.last_hidden_state[:, 0, :].squeeze(0).numpy()
        
        return cls_embedding
    
    def process_single(self, md_content: str) -> np.ndarray:
        """
        Process a single thesis, generate text feature vector 
        
        Args:
            md_content: Thesis content in Markdown format 
        
        Returns:
            768-dim feature vector 
        """
        # Parse structure 
        structure = self.parse_structure(md_content)
        
        # Extract innovation queries 
        queries = self.extract_innovation_queries(structure)
        
        # Select key paragraphs
        key_paragraphs = self.select_key_paragraphs(
            structure['body_paragraphs'],
            queries,
            self.max_top_k
        )
        
        # Encode key paragraphs with Sentence-BERT 
        if key_paragraphs:
            para_embeddings = self.encode_with_sentence_bert(key_paragraphs)
            # Average pooling 
            avg_embedding = para_embeddings.mean(axis=0)
        else:
            avg_embedding = np.zeros(768, dtype=np.float32)
        
        # Encode full text summary with Longformer (title + abstract + key paragraphs)
        full_text = structure['title'] + ' ' + structure['abstract']
        if key_paragraphs:
            full_text += ' ' + ' '.join(key_paragraphs[:5])  # Only use first 5 key paragraphs 
        
        longformer_embedding = self.encode_with_longformer(full_text[:5000])
        
        # Fuse two encodings (weighted average) 
        h_text = 0.3 * avg_embedding + 0.7 * longformer_embedding
        h_text = h_text.astype(np.float32)
        
        # L2 normalization 
        h_text = h_text / (np.linalg.norm(h_text) + 1e-8)
        
        return h_text
    
    def process_file(self, md_path: str) -> np.ndarray:
        """
        Process a single Markdown file 
        
        Args:
            md_path: Markdown file path 
        
        Returns:
            768-dim feature vector 
        """
        with open(md_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return self.process_single(content)
    
    def batch_process(
        self,
        md_dir: str,
        output_dir: str,
        file_pattern: str = "*.md"
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Batch process theses 
        
        Args:
            md_dir: Markdown file directory
            output_dir: Output directory 
            file_pattern: File matching pattern 
        
        Returns:
            (feature_matrix, id_list)
        """
        md_dir = Path(md_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        
        md_files = list(md_dir.glob(file_pattern))
        logger.info(f"Found {len(md_files)} Markdown files")
        
        features = []
        ids = []
        
        for i, md_file in enumerate(md_files):
            try:
                h_text = self.process_file(str(md_file))
                features.append(h_text)
                
                match_id = md_file.stem
                ids.append(match_id)
                
                np.save(output_dir / f"{match_id}_htext.npy", h_text)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(md_files)}...")
                    
            except Exception as e:
                logger.error(f"Failed to process {md_file.name}: {e}")
        
        feature_matrix = np.stack(features)
        logger.info(f"Batch processing complete, total {len(features)} theses, "
                   f"dimension: {feature_matrix.shape}")
        
        return feature_matrix, ids
    
    def get_output_dim(self) -> int:

        return self.output_dim
