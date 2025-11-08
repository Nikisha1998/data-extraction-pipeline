ADOR – Augmented Document Reader
Overview
ADOR is a hybrid financial document reader that can automatically extract named entities from PDF, DOCX, and chat/text files. It leverages rule-based parsing, open-source NER models, and Retrieval-Augmented Generation (RAG) with Large Language Models (LLMs) to deliver robust financial entity recognition across heterogeneous document formats.

Features
PDF Extraction: LLM-RAG pipeline using semantic chunking and vector search for entity extraction from PDFs.

DOCX Parsing: Fast rule-based extraction of financial field values from structured DOCX templates.

Chat/Text NER: Hybrid spaCy (en_core_web_sm) and regex workflow for fast entity tagging in financial chat/text data.

Confidence Scoring: All extracted entities are scored and validated to improve result reliability.

Extensible Output: Results are saved as structured JSON files and chunk metadata is persisted for auditing.

Easy Demo Scripts: Standalone runnable scripts for each file type.


Directory Structure
ADOR_Assignment/
├── data/
│   ├── BankABC_TermSheet_Template.pdf
│   ├── FR001400QV82_AVMAFC_30Jun2028.txt
│   └── ZF4894_ALV_07Aug2026_physical.docx
├── results/
│   ├── chat_output.json
│   ├── docx_output.json
│   ├── extraction_results_*.json
│   └── retrieved_chunks_*.json
├── app.py
├── chat_ner_demo.py
├── docx_parser.py
├── prompt.py
├── requirements.txt
├── README.md


1. Requirements & Installation
pip install -r requirements.txt

2. API Keys Setup
## API Key Configuration

- Create a `.env` file in your project root directory containing:
OPENAI_API_KEY=your-openai-key
GOOGLE_API_KEY=your-google-key

- These keys are required for RAG and LLM features.

3. How to Run (Command Section)
## How to Run

- For PDF: `python app.py`
- For Chat/Text: `python chat_ner_demo.py`
- For DOCX: `python docx_parser.py`

4. Sample Output
## Output

- Results are generated in the `results/` directory as `.json` files, including extracted entities and chunk metadata.

5. Entities Extracted
## Entities Extracted

This tool extracts the following key financial entities, as specified in the assignment:
- Company / Counterparty
- Notional
- ISIN
- Underlying
- Maturity, Coupon, Barrier
- Trade Date, Effective Date
- And more per assignment instructions

6. Testing
## Testing Notes

- Run each script after installation to verify output JSON creation.
- Example: `python docx_parser.py`

7. Contact or Author
Nikisha, nikishabongale12@gmail.com
