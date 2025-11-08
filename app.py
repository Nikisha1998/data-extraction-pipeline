import fitz  # PyMuPDF
import pdfplumber
from typing import Dict, List
from prompt import ENTITY_EXTRACTION_PROMPT, FEW_SHOT_EXAMPLES

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
# from langchain.chains import RetrievalQA

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Debug check
print("Loaded OpenAI key:", os.getenv("OPENAI_API_KEY")[:10], "********")


class PDFPreprocessor:
    """Extract and preprocess text from PDF documents"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        
    def extract_text_pymupdf(self) -> str:
        """Extract text using PyMuPDF"""
        doc = fitz.open(self.pdf_path)
        text_blocks = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text with layout preservation
            text = page.get_text("text")
            text_blocks.append(f"--- Page {page_num + 1} ---\n{text}")
        
        doc.close()
        return "\n\n".join(text_blocks)
    
    def extract_tables(self) -> List[Dict]:
        """Extract tables using pdfplumber"""
        tables = []
        
        with pdfplumber.open(self.pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_tables = page.extract_tables()
                
                for table in page_tables:
                    tables.append({
                        "page": page_num + 1,
                        "data": table
                    })
        
        return tables
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        import re
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers
        text = re.sub(r'Page\s+\d+\s+of\s+\d+', '', text)
        
        # Remove headers/footers patterns
        text = re.sub(r'CONFIDENTIAL.*?\n', '', text)
        
        # Normalize unicode
        text = text.encode('ascii', 'ignore').decode('ascii')
        
        return text.strip()
    
    def process(self) -> Dict[str, any]:
        """Full preprocessing pipeline"""
        
        # Extract text
        full_text = self.extract_text_pymupdf()
        cleaned_text = self.clean_text(full_text)
        
        # Extract tables
        tables = self.extract_tables()
        
        return {
            "text": cleaned_text,
            "tables": tables,
            "num_pages": full_text.count("--- Page"),
            "char_count": len(cleaned_text)
        }
    
# OCR pipeline for scanned documents
from pdf2image import convert_from_path
import pytesseract

def ocr_scanned_pdf(pdf_path: str) -> str:
    """OCR scanned PDF using Tesseract"""
    
    # Convert PDF to images
    images = convert_from_path(pdf_path, dpi=300)
    
    # OCR each page
    text_blocks = []
    for i, image in enumerate(images):
        text = pytesseract.image_to_string(image, lang='eng')
        text_blocks.append(f"--- Page {i+1} ---\n{text}")
    
    return "\n\n".join(text_blocks)

# from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

class DocumentChunker:
    """Intelligent document chunking for RAG"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize text splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk_text(self, text: str) -> List[Dict]:
        """Split text into overlapping chunks"""
        
        # Create chunks
        chunks = self.splitter.split_text(text)
        
        # Add metadata
        chunk_objects = []
        for i, chunk in enumerate(chunks):
            chunk_objects.append({
                "id": f"chunk_{i}",
                "text": chunk,
                "index": i,
                "length": len(chunk)
            })
        
        return chunk_objects
    
    def semantic_chunking(self, text: str) -> List[Dict]:
        """Advanced: chunk based on semantic similarity"""
        
        # Split into sentences
        sentences = text.split('. ')
        
        # Group sentences with similar embeddings
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(sentences)
        
        # Cluster and group (simplified)
        chunks = []
        current_chunk = []
        
        for i, sentence in enumerate(sentences):
            current_chunk.append(sentence)
            
            # Check if chunk is large enough
            if len('. '.join(current_chunk)) > self.chunk_size:
                chunks.append({
                    "id": f"semantic_chunk_{len(chunks)}",
                    "text": '. '.join(current_chunk),
                    "index": len(chunks)
                })
                current_chunk = []
        
        # Add remaining
        if current_chunk:
            chunks.append({
                "id": f"semantic_chunk_{len(chunks)}",
                "text": '. '.join(current_chunk),
                "index": len(chunks)
            })
        
        return chunks
    
# from sentence_transformers import SentenceTransformer
import numpy as np

class EmbeddingGenerator:
    """Generate embeddings for document chunks"""
    
    def __init__(self, model_name: str = "all-mpnet-base-v2"):
        # Options:
        # - all-mpnet-base-v2: Best quality (768 dim)
        # - all-MiniLM-L6-v2: Faster, smaller (384 dim)
        # - text-embedding-ada-002: OpenAI (1536 dim)
        
        self.model = SentenceTransformer(model_name)
    
    def generate_embeddings(self, chunks: List[Dict]) -> np.ndarray:
        """Generate embeddings for all chunks"""
        
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True
        )
        
        return embeddings
    
    def generate_openai_embeddings(self, texts: List[str]) -> np.ndarray:
        """Alternative: Use OpenAI embeddings API"""
        import openai
        
        embeddings = []
        for text in texts:
            response = openai.Embedding.create(
                input=text,
                model="text-embedding-ada-002"
            )
            embeddings.append(response['data'][0]['embedding'])
        
        return np.array(embeddings)
    
import faiss
import pickle

class VectorStore:
    """Store and retrieve document embeddings"""
    
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)
        self.chunks = []
    
    def add_documents(self, chunks: List[Dict], embeddings: np.ndarray):
        """Add document chunks to vector store"""
        
        # Store embeddings in FAISS
        self.index.add(embeddings.astype('float32'))
        
        # Store chunk metadata
        self.chunks.extend(chunks)
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """Retrieve top-k most similar chunks"""
        
        # Search index
        distances, indices = self.index.search(
            query_embedding.reshape(1, -1).astype('float32'),
            k
        )
        
        # Return matching chunks with scores
        results = []
        for i, idx in enumerate(indices[0]):
            results.append({
                "chunk": self.chunks[idx],
                "score": float(distances[0][i])
            })
        
        return results
    
    def save(self, path: str):
        """Persist vector store to disk"""
        faiss.write_index(self.index, f"{path}/index.faiss")
        
        with open(f"{path}/chunks.pkl", 'wb') as f:
            pickle.dump(self.chunks, f)

class RAGExtractor:
    """RAG-based entity extraction from PDFs"""
    
    def __init__(self, llm_model: str = "gpt-4-turbo"):
        self.llm_model = llm_model
        self.embedding_model = SentenceTransformer('all-mpnet-base-v2')
        self.vector_store = VectorStore()
    
    def index_document(self, pdf_path: str):
        """Process and index a PDF document"""
        
        # 1. Extract text
        preprocessor = PDFPreprocessor(pdf_path)
        doc_data = preprocessor.process()
        
        # 2. Chunk document
        chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
        chunks = chunker.chunk_text(doc_data["text"])
        
        # 3. Generate embeddings
        chunk_texts = [c["text"] for c in chunks]
        embeddings = self.embedding_model.encode(chunk_texts)
        
        # 4. Store in vector DB
        self.vector_store.add_documents(chunks, embeddings)
        
        return len(chunks)
    
    def retrieve_context(self, query: str, k: int = 5) -> str:
        """Retrieve relevant context for a query"""
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0]
        
        # Search vector store
        results = self.vector_store.search(query_embedding, k=k)
        
        # Concatenate retrieved chunks
        context = "\n\n---\n\n".join([r["chunk"]["text"] for r in results])
        
        return context
    
    def extract_entities(self, entity_queries: Dict[str, str]) -> Dict[str, str]:
        """Extract entities using RAG"""
        
        extracted_entities = {}
        
        for entity_name, query in entity_queries.items():
            # Retrieve relevant context
            context = self.retrieve_context(query, k=5)
            
            # Construct prompt
            prompt = ENTITY_EXTRACTION_PROMPT.format(context=context,
                                        FEW_SHOT_EXAMPLES=FEW_SHOT_EXAMPLES             
                                                     )
            
            # Call LLM
            response = self.call_llm(prompt)
            
            # Parse response
            try:
                entities = json.loads(response)
                extracted_entities.update(entities)
            except json.JSONDecodeError:
                # Fallback parsing
                extracted_entities[entity_name] = "Extraction failed"
        
        return extracted_entities
    

    def call_llm(self, prompt: str) -> str:
        """Call LLM API with Gemini and pattern matching fallback"""
        
        # Try Gemini API
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            api_key = os.getenv("GOOGLE_API_KEY")
            if api_key:
                llm = ChatGoogleGenerativeAI(
                    model="gemini-2.0-flash-exp",  # Free tier model
                    temperature=0.1,
                    max_output_tokens=1024,
                    google_api_key=api_key
                )
                
                # Modify prompt to ensure JSON output
                json_prompt = f"{prompt}\n\nIMPORTANT: Respond ONLY with valid JSON. No explanations, no markdown, just the JSON object."
                
                response = llm.invoke(json_prompt)
                content = response.content
                
                # Clean response
                content = content.strip()
                
                # Remove markdown code blocks if present
                if "```json" in content:
                    content = re.search(r'```json\n(.*?)\n```', content, re.DOTALL)
                    if content:
                        content = content.group(1)
                elif "```" in content:
                    content = re.search(r'```\n(.*?)\n```', content, re.DOTALL)
                    if content:
                        content = content.group(1)
                
                # Validate JSON
                try:
                    json.loads(content)
                    print(f"✅ Gemini extraction successful")
                    return content
                except json.JSONDecodeError:
                    print(f"⚠️ Gemini returned invalid JSON, using fallback...")
            
        except Exception as e:
            print(f"⚠️ Gemini API failed: {e}")
    
ENTITY_QUERIES = {
    "Company": "Company: Name of company receiving investment",
    "Investor": "Investor: Name of fund or investing entity",
    "Pre-money Valuation": "Pre-money Valuation: valuation before investment",
    "Amount of Financing": "Amount of Financing: total investment amount",
    "Exit Period": "Exit rights exit period months exit timeline",
    "Board of Directors": "Board composition directors board seats",
    "Liquidation Preference": "Liquidation preference 1x 2x preference waterfall",
    "Exit Rights": "Exit rights buyback IPO sale listing exit"
}


import json
import re

class ResponseParser:
    """Parse and validate LLM responses"""
    
    def parse_json_response(self, response: str) -> Dict:
        """Extract JSON from LLM response"""
        
        # Try direct JSON parsing
        try:
            return json.loads(response)
        except json.JSONDecodeError:
            pass
        
        # Extract JSON from markdown code blocks
        json_match = re.search(r'```json\n(.*?)\n```', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass
        
        # Extract JSON from anywhere in response
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        
        return None
    
    def validate_entities(self, entities: Dict) -> Dict:
        """Validate extracted entities"""
        
        validated = {}
        
        for key, value in entities.items():
            # Skip empty or N/A values
            if value in [None, "", "N/A", "Not specified", "Not found"]:
                validated[key] = None
                continue
            
            # Validate specific entity types
            if key == "ISIN":
                if re.match(r'^[A-Z]{2}[A-Z0-9]{10}', value):
                    validated[key] = value
                else:
                    validated[key] = None
            
            elif key in ["Pre-money Valuation", "Amount of Financing"]:
                # Check if contains currency and number
                if re.search(r'[\$€£₹]\s*[\d,]+|[\d,]+\s*(?:million|crore)', value, re.IGNORECASE):
                    validated[key] = value
                else:
                    validated[key] = None
            
            elif key == "Exit Period":
                # Check if contains time unit
                if re.search(r'\d+\s*(?:months|years)', value, re.IGNORECASE):
                    validated[key] = value
                else:
                    validated[key] = None
            
            else:
                validated[key] = value
        
        return validated

class ConfidenceScorer:
    """Assign confidence scores to extracted entities"""
    
    def score_entity(self, entity_value: str, context: str) -> float:
        """Calculate confidence score (0-1)"""
        
        if not entity_value or entity_value in ["N/A", "Not specified"]:
            return 0.0
        
        score = 0.5  # Base score
        
        # Boost if exact match in context
        if entity_value in context:
            score += 0.3
        
        # Boost if matches expected pattern
        if self.matches_pattern(entity_value):
            score += 0.2
        
        # Penalize if too short or generic
        if len(entity_value) < 3:
            score -= 0.2
        
        return min(max(score, 0.0), 1.0)
    
    def matches_pattern(self, value: str) -> bool:
        """Check if value matches expected patterns"""
        
        patterns = [
            r'[\$€£₹]\s*[\d,]+',  # Currency
            r'\d+\s*(?:million|mio|crore)',  # Amounts
            r'\d+\s*(?:months|years)',  # Periods
            r'[A-Z]{2}[A-Z0-9]{10}',  # ISIN
            r'^\d+X',  # Multiples (2X, 1.5X)
        ]
        
        for pattern in patterns:
            if re.search(pattern, value, re.IGNORECASE):
                return True
        
        return False

import datetime

def save_results(output_dir, pdf_path, scored_entities, extractor):
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # 1️⃣ Save vector store (FAISS index + chunk metadata)
    vector_path = os.path.join(output_dir, f"vectorstore_{timestamp}")
    os.makedirs(vector_path, exist_ok=True)
    extractor.vector_store.save(vector_path)

    # 2️⃣ Save extracted chunks used in RAG search
    chunks_file = os.path.join(output_dir, f"retrieved_chunks_{timestamp}.json")
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(extractor.vector_store.chunks, f, indent=2)

    # 3️⃣ Save entity extraction results
    results_file = os.path.join(output_dir, f"extraction_results_{timestamp}.json")

    payload = {
        "document": pdf_path,
        "timestamp": timestamp,
        "model": "gpt-4-turbo",
        "extraction_method": "llm-rag",
        "entities": scored_entities,
        "vectorstore_path": vector_path,
        "retrieved_chunks_path": chunks_file
    }

    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"✅ Saved vector store to: {vector_path}")
    print(f"✅ Saved chunks metadata to: {chunks_file}")
    print(f"✅ Saved extraction result to: {results_file}")


def extract_from_pdf(pdf_path: str) -> Dict:
    """Complete extraction pipeline"""
    
    print("🔄 Starting PDF entity extraction...")
    
    # 1. Initialize RAG extractor
    extractor = RAGExtractor(llm_model="gpt-3.5-turbo")
    
    # 2. Index document
    print("📄 Indexing document...")
    num_chunks = extractor.index_document(pdf_path)
    print(f"✅ Created {num_chunks} chunks")
    
    # 3. Extract entities using RAG
    print("🧠 Extracting entities...")
    entities = extractor.extract_entities(ENTITY_QUERIES)
    
    # 4. Parse and validate
    parser = ResponseParser()
    validated_entities = parser.validate_entities(entities)
    
    # 5. Score confidence
    scorer = ConfidenceScorer()
    scored_entities = {}
    
    for key, value in validated_entities.items():
        if value:
            context = extractor.retrieve_context(ENTITY_QUERIES[key], k=3)
            confidence = scorer.score_entity(value, context)
            scored_entities[key] = {
                "value": value,
                "confidence": confidence
            }
        else:
            scored_entities[key] = {
                "value": None,
                "confidence": 0.0
            }
    
    print("✅ Extraction complete")
    
    save_results(
        output_dir="results",
        pdf_path=pdf_path,
        scored_entities=scored_entities,
        extractor=extractor
    )

    return {
        "document": pdf_path,
        "entities": scored_entities,
        "extraction_method": "llm-rag",
        "model": "gpt-4-turbo"
    }

# Usage
result = extract_from_pdf("data\BankABC_TermSheet_Template.pdf")
print(json.dumps(result, indent=2))