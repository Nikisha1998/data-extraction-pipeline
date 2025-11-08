
FEW_SHOT_EXAMPLES = """
# Example 1

Document Text:
"The Company, Acme Technologies Inc., will receive $5 million from Growth Ventures LP. 
The pre-money valuation is agreed at $20 million. The Board will consist of 3 directors: 
2 from founders and 1 from Growth Ventures. The Investor has the right to exit within 
5 years at 2X the investment or fair market value, whichever is higher."

Output:
{{
  "Company": "Acme Technologies Inc.",
  "Investor": "Growth Ventures LP",
  "Pre-money Valuation": "$20 million",
  "Amount of Financing": "$5 million",
  "Exit Period": "5 years",
  "Board of Directors": "3 directors (2 founders, 1 investor)",
  "Liquidation Preference": "2X",
  "Exit Rights": "Exit within 5 years at 2X investment or FMV"
}}

# Example 2

Document Text:
"Summit Capital (Investor) proposes to invest Rs. 10 crores in Beta Solutions Private Limited 
(Company). Valuation pre-money: Rs. 40 crores. Exit provisions: Investor may exit after 
60 months. Liquidation: 1.5X preference."

Output:
{{
  "Company": "Beta Solutions Private Limited",
  "Investor": "Summit Capital",
  "Pre-money Valuation": "Rs. 40 crores",
  "Amount of Financing": "Rs. 10 crores",
  "Exit Period": "60 months",
  "Board of Directors": "Not specified",
  "Liquidation Preference": "1.5X",
  "Exit Rights": "Exit after 60 months with 1.5X liquidation preference"
}}

---

Now extract entities from the following document:
"""


ENTITY_EXTRACTION_PROMPT = """
You are a financial document analyst specialized in extracting structured entities from investment term sheets and related agreements.

IMPORTANT:
- Think step-by-step internally if needed, BUT DO NOT output any chain-of-thought or analysis.
- Output ONLY a single valid JSON object (no explanations, no text, no markdown).
- Use "Not specified" for any field you cannot confidently find in the document.
- Preserve currency symbols and exact phrasing as it appears in the document when possible.

Task: Extract the following entities from the document text below.

1. Company: Full legal name of the company receiving investment
2. Investor: Name of the investing party/fund
3. Pre-money Valuation: Company valuation before investment (include currency & words like 'million', 'crore' etc.)
4. Amount of Financing: Total investment amount (include currency)
5. Exit Period: Timeframe for investor exit (in months or years)
6. Board of Directors: Composition after investment (e.g., '3 directors: 2 founders, 1 investor')
7. Liquidation Preference: Investor preference multiple (e.g., '2X', '1.5X')
8. Exit Rights: Short summary of investor exit mechanisms (include key conditions)

FEW-SHOT EXAMPLES:
{FEW_SHOT_EXAMPLES}

DOCUMENT TEXT:
{context}

FINAL OUTPUT:
Return ONLY this exact JSON object (replace values). If a value is not present, use "Not specified". Do NOT include any extra keys.

{{
  "Company": "",
  "Investor": "",
  "Pre-money Valuation": "",
  "Amount of Financing": "",
  "Exit Period": "",
  "Board of Directors": "",
  "Liquidation Preference": "",
  "Exit Rights": ""
}}
"""


COT_PROMPT = """
You are extracting financial entities from a term sheet. Think step-by-step:

# Document Context
{context}

# Extraction Process

Step 1: Identify the company name
Look for: "Company:", legal entity names, party receiving investment
Found: [Analyze the text]

Step 2: Identify the investor
Look for: "Investor:", "Proposed by", investing fund/entity name
Found: [Analyze the text]

Step 3: Find pre-money valuation
Look for: "Pre-money Valuation:", valuation figures before investment
Found: [Analyze the text]

Step 4: Find financing amount
Look for: "Amount of Financing:", investment quantum, tranche details
Found: [Analyze the text]

Step 5: Find exit period
Look for: "Exit Period", "Exit Rights", timeframes in months/years
Found: [Analyze the text]

Step 6: Identify board composition
Look for: "Board of Directors:", director allocation, board seats
Found: [Analyze the text]

Step 7: Find liquidation preference
Look for: "Liquidation Preference:", multiple (1X, 2X), preference terms
Found: [Analyze the text]

Step 8: Extract exit rights
Look for: Exit mechanisms, buyback, IPO, sale provisions
Found: [Analyze the text]

# Final Structured Output
Based on the analysis above, provide the JSON:
{{
  "Company": "...",
  "Investor": "...",
  ...
}}
"""