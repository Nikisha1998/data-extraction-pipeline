"""
ADOR - Augmented Document Reader
Chat NER Demo - Named Entity Recognition for Financial Chat Data

This script uses spaCy NER model combined with custom financial pattern matching
to extract entities from chat/text files.

Input: FR001400QV82_AVMAFC_30Jun2028.txt
Output: JSON with extracted entities
"""

import re
import json
import spacy
from typing import Dict, List, Optional
from datetime import datetime


class ChatFinancialNER:
    """NER-based parser for financial chat/text data"""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.text = self._load_text()
        
        # Load spaCy model
        # try:
        #     self.nlp = spacy.load("en_core_web_sm")
        # except OSError:
        #     print("Downloading spaCy model...")
        #     import subprocess
        #     subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        #     self.nlp = spacy.load("en_core_web_sm")
    
        try:
            import en_core_web_sm
            self.nlp = en_core_web_sm.load()
        except ImportError:
            import spacy
            from spacy.cli import download
            print("Downloading spaCy model...")
            download("en_core_web_sm")
            self.nlp = spacy.load("en_core_web_sm")


    def _load_text(self) -> str:
        """Load text from file"""
        with open(self.filepath, 'r', encoding='utf-8') as f:
            return f.read()
    
    def extract_with_spacy(self) -> List[Dict]:
        """Use spaCy to extract named entities"""
        doc = self.nlp(self.text)
        entities = []
        
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char
            })
        
        return entities
    
    def extract_isin(self) -> Optional[str]:
        """Extract ISIN code (12 alphanumeric characters)"""
        pattern = r'\b([A-Z]{2}[A-Z0-9]{10})\b'
        match = re.search(pattern, self.text)
        return match.group(1) if match else None
    
    def extract_underlying(self) -> Optional[str]:
        """Extract underlying security name"""
        # Pattern: ISIN followed by name and date
        pattern = r'[A-Z]{2}[A-Z0-9]{10}\s+([A-Z\s]+(?:FLOAT)?)\s+(\d{2}/\d{2}/\d{2,4})'
        match = re.search(pattern, self.text)
        
        if match:
            name = match.group(1).strip()
            date = match.group(2)
            return f"{name} {date}"
        return None
    
    def extract_counterparty(self) -> Optional[str]:
        """Extract counterparty/bank name"""
        # Look for common bank patterns
        patterns = [
            r'(?:regarding|from|with)\s+([A-Z][A-Z\s]+(?:BANK|CAPITAL|GROUP|ABC))',
            r'\b([A-Z]{2,}\s+(?:BANK|ABC))\b',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    def extract_notional(self) -> Optional[str]:
        """Extract notional amount"""
        patterns = [
            r'(\d+)\s+mio',
            r'(\d+)\s+million',
            r'(\d+(?:,\d+)?)\s+m\b',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.text, re.IGNORECASE)
            if match:
                return f"{match.group(1)} mio"
        return None
    
    def extract_maturity(self) -> Optional[str]:
        """Extract maturity period"""
        # patterns = [
        #     r'(\d+Y\s+\w+)',
        #     r'(\d+\s+year[s]?)',
        #     r'maturity[:\s]+([^\n]+)',
        # ]

        patterns = [
            r'(\d+Y\s+\w+)',
            r'(\d+\s*Y)',
            r'(\d+\s+year[s]?)',
            r'maturity[:\s]+([^\n]+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None
    
    def extract_offer_bid(self) -> Dict[str, Optional[str]]:
        """Extract offer and bid rates"""
        result = {"Offer": None, "Bid": None}
        
        # Pattern for rates like "estr+45bps"
        offer_pattern = r'offer[:\s]+(\w+\+\d+\s*bps)'
        bid_pattern = r'bid[:\s]+(\w+\+\d+\s*bps)'
        
        offer_match = re.search(offer_pattern, self.text, re.IGNORECASE)
        bid_match = re.search(bid_pattern, self.text, re.IGNORECASE)
        
        if offer_match:
            result["Offer"] = offer_match.group(1)
        if bid_match:
            result["Bid"] = bid_match.group(1)
        
        return result
    
    def extract_payment_frequency(self) -> Optional[str]:
        """Extract payment frequency"""
        patterns = [
            r'(Quarterly|Monthly|Annual|Semi-annual)\s+(?:interest\s+)?payment',
            r'payment\s+frequency[:\s]+(\w+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.text, re.IGNORECASE)
            if match:
                return match.group(1).capitalize()
        return None
    
    def extract_all_entities(self) -> Dict[str, str]:
        """Extract all financial entities"""
        
        # Run spaCy NER
        spacy_entities = self.extract_with_spacy()
        
        # Extract specific financial entities
        entities = {}
        
        # Counterparty
        counterparty = self.extract_counterparty()
        if counterparty:
            entities["Counterparty"] = counterparty
        
        # Notional
        notional = self.extract_notional()
        if notional:
            entities["Notional"] = notional
        
        # ISIN
        isin = self.extract_isin()
        if isin:
            entities["ISIN"] = isin
        
        # Underlying
        underlying = self.extract_underlying()
        if underlying:
            entities["Underlying"] = underlying
        
        # Maturity
        maturity = self.extract_maturity()
        if maturity:
            entities["Maturity"] = maturity
        
        # Offer/Bid
        rates = self.extract_offer_bid()
        if rates["Offer"]:
            entities["Offer"] = rates["Offer"]
        if rates["Bid"]:
            entities["Bid"] = rates["Bid"]
        
        # Payment Frequency
        freq = self.extract_payment_frequency()
        if freq:
            entities["PaymentFrequency"] = freq
        
        return entities, spacy_entities


def main():
    """Main execution function"""
    
    # Input file path
    input_file = "data\FR001400QV82_AVMAFC_30Jun2028.txt"
    output_file = "results\chat_output.json"
    
    print("=" * 60)
    print("ADOR - Chat NER Financial Entity Extractor")
    print("=" * 60)
    print(f"\nProcessing: {input_file}")
    print("-" * 60)
    
    try:
        # Initialize NER parser
        parser = ChatFinancialNER(input_file)
        
        # Extract entities
        entities, spacy_entities = parser.extract_all_entities()
        
        # Display results
        print("\n📊 EXTRACTED FINANCIAL ENTITIES:\n")
        for key, value in entities.items():
            print(f"  {key:.<30} {value}")
        
        print("\n\n🧠 SPACY NER DETECTED ENTITIES:\n")
        if spacy_entities:
            for ent in spacy_entities:
                print(f"  {ent['text']:.<30} [{ent['label']}]")
        else:
            print("  No general entities detected by spaCy")
        
        # Save to JSON
        output_data = {
            "document": input_file,
            "extraction_timestamp": datetime.now().isoformat(),
            "extraction_method": "ner-model",
            "model": "spacy en_core_web_sm + custom patterns",
            "financial_entities": entities,
            "spacy_entities": spacy_entities
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n✅ Results saved to: {output_file}")
        print(f"✅ Total financial entities extracted: {len(entities)}")
        print(f"✅ Total spaCy entities detected: {len(spacy_entities)}")
        print("=" * 60)
        
        return entities
        
    except FileNotFoundError:
        print(f"\n❌ Error: File '{input_file}' not found!")
        print("Please ensure the TXT file is in the same directory.")
        return None
    except Exception as e:
        print(f"\n❌ Error during extraction: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()