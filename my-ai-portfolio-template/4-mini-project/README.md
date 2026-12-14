# Email Phishing Analyzer

A Streamlit app that checks email CSVs for common warning signs, requests phishing
classifications from Groq, displays confidence and warning signs, and reports
accuracy, phishing precision, and phishing recall when ground-truth labels exist.

## Setup

1. Install Python 3.10 or later.
2. Create and activate a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and paste your Groq API key after
   `GROQ_API_KEY=`. The `.env` file is ignored by Git. Optionally change
   `GROQ_MODEL` to another model enabled for your Groq account.
5. Start the app:

   ```powershell
   streamlit run app.py
   ```

link = https://my-ai-portfolio-byz4mabnvu2tsxpwvsewp3.streamlit.app/   

The included `emails.csv` is loaded as a sample when no upload is selected. You
can upload another CSV from the sidebar. The required columns are `sender`,
`subject`, and `body`. `email_id`, `has_link`, and `label` are optional. Set
`label` to `Phishing` or `Legitimate` to enable ground-truth evaluation.

Rule checks look for urgent language, links, and sender/link domain mismatches.
The AI evaluation sends one request per email classified; use the row limit to
control the size of an evaluation.
