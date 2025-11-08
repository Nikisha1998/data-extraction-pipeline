"""
ADOR - Augmented Document Reader
DOCX Parser - Rule-Based Entity Extraction

This script extracts financial entities from DOCX files using regex patterns.
Input: ZF4894_ALV_07Aug2026_physical.docx
Output: JSON with extracted entities
"""

import re
import json
from docx import Document
from typing import Dict, Optional
from datetime import datetime


class DOCXFinancialParser:
    """Rule-based parser for financial DOCX documents"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.doc = Document(filepath)
        self.full_text = self._extract_full_text()
        
    def _extract_full_text(self) -> str:
        """Extract all text from document including tables"""
        text_parts = []
        
        # Extract from paragraphs
        for para in self.doc.paragraphs:
            text_parts.append(para.text)
        
        # Extract from tables
        for table in self.doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    text_parts.append(cell.text)
        
        return "\n".join(text_parts)
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text"""
        # Remove multiple spaces and newlines
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def extract_counterparty(self) -> Optional[str]:
        """Extract counterparty (Party A)"""
        patterns = [
            r'Party A[:\s]+([A-Z\s]+?)(?:\n|Party B)',
            r'Counterparty[:\s]+([A-Z\s]+?)(?:\n|$)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.full_text, re.IGNORECASE)
            if match:
                return self._clean_text(match.group(1))
        return None
    
    def extract_initial_valuation_date(self) -> Optional[str]:
        """Extract initial valuation date"""
        patterns = [
            r'Initial Valuation\s*Date[:\s]+(\d{1,2}\s+\w+\s+\d{4})',
            r'Initial Valuation\s*Date[:\s]+(\d{4}-\d{2}-\d{2})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.full_text, re.IGNORECASE)
            if match:
                return self._clean_text(match.group(1))
        return None
    
    def extract_notional(self) -> Optional[str]:
        """Extract notional amount"""
        patterns = [
            r'Notional Amount[:\s\(N\)]+([A-Z]{3}\s+[\d,]+(?:\.\d+)?\s+(?:million|mio|m)?)',
            r'Notional[:\s]+([A-Z]{3}\s+[\d,]+(?:\.\d+)?\s+(?:million|mio|m)?)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.full_text, re.IGNORECASE)
            if match:
                return self._clean_text(match.group(1))
        return None
    
    def extract_valuation_date(self) -> Optional[str]:
        """Extract valuation date (not initial)"""
        # Look for "Valuation Date" that's not "Initial Valuation Date"
        pattern = r'(?<!Initial )Valuation Date[:\s]+(\d{1,2}\s+\w+\s+\d{4})'
        match = re.search(pattern, self.full_text, re.IGNORECASE)
        
        if match:
            return self._clean_text(match.group(1))
        return None
    
    def extract_maturity(self) -> Optional[str]:
        """Extract maturity/termination date"""
        patterns = [
            r'Termination Date[:\s]+(\d{1,2}\s+\w+\s+\d{4})',
            r'Maturity[:\s]+(\d{1,2}\s+\w+\s+\d{4})',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.full_text, re.IGNORECASE)
            if match:
                return self._clean_text(match.group(1))
        return None
    
    def extract_underlying(self) -> Optional[str]:
        """Extract underlying asset with ISIN"""
        pattern = r'Underlying[:\s]+([^\n]+?ISIN[:\s]+[A-Z0-9]+[^\n]*?)(?:\n|Exchange)'
        match = re.search(pattern, self.full_text, re.IGNORECASE | re.DOTALL)
        
        if match:
            underlying_text = self._clean_text(match.group(1))
            # Clean up extra text after Reuters code
            underlying_text = re.sub(r'\).*$', ')', underlying_text)
            return underlying_text
        return None
    
    def extract_coupon(self) -> Optional[str]:
        """Extract coupon rate"""
        patterns = [
            r'Coupon\s*\(C\)[:\s]+([\d.]+%?)',
            r'Coupon[:\s]+([\d.]+%?)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.full_text, re.IGNORECASE)
            if match:
                coupon = match.group(1)
                if not coupon.endswith('%'):
                    coupon += '%'
                return coupon
        return None
    
    def extract_barrier(self) -> Optional[str]:
        """Extract barrier percentage"""
        patterns = [
            r'Barrier\s*\(B\)[:\s]+([\d.]+%)',
            r'Barrier[:\s]+([\d.]+%)',
            r'Barrier\s+([\d.]+)%',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.full_text, re.IGNORECASE)
            if match:
                barrier = match.group(1)
                if not barrier.endswith('%'):
                    barrier += '%'
                return barrier
        return None
    
    def extract_calendar(self) -> Optional[str]:
        """Extract business day calendar"""
        pattern = r'Business Day[:\s]+([A-Z]+)'
        match = re.search(pattern, self.full_text, re.IGNORECASE)
        
        if match:
            return match.group(1)
        return None
    
    def extract_all_entities(self) -> Dict[str, str]:
        """Extract all financial entities from the document"""
        entities = {
            "Counterparty": self.extract_counterparty(),
            "Initial Valuation Date": self.extract_initial_valuation_date(),
            "Notional": self.extract_notional(),
            "Valuation Date": self.extract_valuation_date(),
            "Maturity": self.extract_maturity(),
            "Underlying": self.extract_underlying(),
            "Coupon": self.extract_coupon(),
            "Barrier": self.extract_barrier(),
            "Calendar": self.extract_calendar(),
        }
        
        # Remove None values
        return {k: v for k, v in entities.items() if v is not None}


def main():
    """Main execution function"""
    
    # Input file path
    input_file = "data\ZF4894_ALV_07Aug2026_physical.docx"
    output_file = "results\docx_output.json"
    
    print("=" * 60)
    print("ADOR - DOCX Financial Entity Extractor")
    print("=" * 60)
    print(f"\nProcessing: {input_file}")
    print("-" * 60)
    
    try:
        # Initialize parser
        parser = DOCXFinancialParser(input_file)
        
        # Extract entities
        entities = parser.extract_all_entities()
        
        # Display results
        print("\n📊 EXTRACTED ENTITIES:\n")
        for key, value in entities.items():
            print(f"  {key:.<30} {value}")
        
        # Save to JSON
        output_data = {
            "document": input_file,
            "extraction_timestamp": datetime.now().isoformat(),
            "extraction_method": "rule-based",
            "entities": entities
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Results saved to: {output_file}")
        print(f"✅ Total entities extracted: {len(entities)}")
        print("=" * 60)
        
        return entities
        
    except FileNotFoundError:
        print(f"\n❌ Error: File '{input_file}' not found!")
        print("Please ensure the DOCX file is in the same directory.")
        return None
    except Exception as e:
        print(f"\n❌ Error during extraction: {str(e)}")
        return None


if __name__ == "__main__":
    main()