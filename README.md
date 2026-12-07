# Academic Policy Assistant — Faculty Workshop

## Project layout
```
workshop/
├── .env.example        Template for your .env file
├── documents/          Markdown (.md) files to be indexed (handbook, syllabus, regulations)
├── api/                Mock attendance API (json-server)
│   ├── db.json         Students, courses and attendance records
│   └── package.json
├── src/
│   ├── step1_prompting.py     Module 1: prompts
│   ├── step2_model.py         Module 2: Gemini call, structured output
│   ├── step3_embeddings.py    Module 3: chunking, embeddings, Qdrant
│   ├── step4_rag.py           Module 4: RAG with citations
│   ├── step5_tools.py         Module 5: calculators, function calling
│   ├── step6_agent.py         Module 6: agent loop
│   └── assistant.py           Final tool (all steps in one file)
└── requirements.txt
```

## Prerequisites
- Python 3.11 or 3.12 (PyTorch may not support newer versions yet)
- Docker Desktop or Docker Engine, to run Qdrant
- Node.js 18 or newer, to run the mock attendance API
- A Gemini API key
- University policy PDFs (handbook, syllabus, examination regulations)

## Setup

1. Create a virtual environment and install the packages.
   ```bash
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Start Qdrant (the vector database). Run this once.
   ```bash
   # Install Qdrant, if not installed
   docker pull qdrant/qdrant
   docker run -d --name workshop-qdrant \
     -p 6333:6333 -p 6334:6334 \
     -v qdrant_storage:/qdrant/storage \
     qdrant/qdrant:latest
   ```
   On Windows PowerShell, write the command on one line, without the `\`.
   Later, use `docker stop workshop-qdrant` and `docker start workshop-qdrant`.
   The indexed data stays in the `qdrant_storage` volume.
   To confirm that Qdrant is running, open http://localhost:6333/dashboard.

3. Set the Gemini API key in a `.env` file. The scripts load it automatically.
   ```bash
   cp .env.example .env               # Windows: copy .env.example .env
   ```
   Then open `.env` and replace `YOUR_KEY` with your key. The file is ignored by git.
   A normal environment variable (`export GEMINI_API_KEY=...`) also works and
   takes priority over `.env`.

4. Put your Markdown (`.md`) files in the `documents/` folder. Step 3 reads `.md` files.
   (`assistant.py` still reads PDFs, until it is updated to match step 3.)

## Attendance API (mock server)
The attendance tool calls an HTTP API. We host a JSON file as that API with
[json-server](https://github.com/typicode/json-server) (version 0.17.4).
Open a **second terminal** and keep it running:
```bash
cd api
npm install        # one time
npm start          # serves http://localhost:3000
```
Try it in a browser or with curl:
```bash
curl "http://localhost:3000/attendance?studentId=CS23B001&courseCode=CS201"
curl "http://localhost:3000/students"
```
The data has 12 students, 3 courses (CS201, CS204, MA203) and 36 attendance
records in `api/db.json`. Some students are above 75%, some are borderline and
some are short. For example, `CS23B001` has 18 of 25 classes in `CS201` (72%).
The server reloads when you edit `db.json`. To use another address, set
`ATTENDANCE_API_URL` in `.env`.

## Run
Always run the commands from the project root (the `workshop` folder), not from
inside `src`. The `documents/` folder is found relative to where you run.

### Step by step (one script per module)
```bash
python src/step1_prompting.py
python src/step2_model.py --ask "What is a hallucination in an LLM?"
python src/step2_model.py --classify "A student attended 18 of 25 classes. Does the student meet the rule?"
python src/step3_embeddings.py --index     # Markdown files in documents/
python src/step3_embeddings.py --search "What happens if a student misses an exam?"
python src/step4_rag.py "What does the exam policy say about missed exams?"
python src/step5_tools.py "How many classes did CS23B001 attend in CS201, out of how many held?"   # needs the attendance API
python src/step6_agent.py "Find the attendance rule in the examination regulations, calculate the attendance of a student who attended 18 of 25 classes, and tell me whether the student meets the requirement."
```
Steps 3 to 6 need Qdrant running and the PDFs indexed. Steps 2, 4, 5 and 6 need
the Gemini key. Steps 5 and 6 also need the attendance API for roll-number questions.

### Final tool
```bash
python src/assistant.py --check      # check Qdrant and the collection
python src/assistant.py --index      # read and index the PDFs (one time)
python src/assistant.py              # start the interactive assistant
```
Optional structured-output demo:
```bash
python src/assistant.py --classify "A student attended 18 of 25 classes. Does the student meet the rule?"
```

## Workshop mapping
1. Prompting: `SYSTEM_INSTRUCTION`, `build_prompt_template`
2. Foundation models: `gemini_request`, `gemini_text`, `structured_output_demo`
3. Embeddings/vector DBs: `parse_pdf`, `chunk_text`, `embed_documents`, Qdrant REST functions
4. RAG: `search_policy`, `format_context`, `answer_with_rag`
5. Tools/function calling: `get_attendance_record` (API), attendance/marks functions and `FUNCTION_DECLARATIONS`
6. Agent loop: `run_agent`
7. Reliability/safety: grounding rules, tool allow-list, step limit, source review
8. Wrap-up: discuss deployment, evaluation, privacy and human oversight

## Troubleshooting
- `No PDF files found`: you are probably running from inside `src`. Go to the project root.
- `Connection refused` on port 6333: Qdrant is not running. Run `docker start workshop-qdrant`.
- `Set GEMINI_API_KEY`: add the key to `.env` in the project root, and run from there.

## Important
- The sample attendance and marks tools require the policy threshold as an input.
  The model must retrieve the threshold from the university documents; it must not
  guess it. For a production build, add deterministic extraction/validation of
  policy thresholds before allowing a final eligibility decision.
- The sample uses character-based chunking for teaching clarity. Tune chunk size,
  overlap, retrieval threshold and top-k against your own policy documents.
- Review policy answers with an authorized human before using them for official
  student decisions. Do not index confidential student records for this exercise.

## Re-indexing after changing the chunking
Chunks from an older run stay in Qdrant. To start clean, delete the collection
and index again:
```bash
curl -X DELETE http://localhost:6333/collections/university_policies
python src/step3_embeddings.py --index
```

## Example agent question (uses all tools)
```bash
python src/step6_agent.py "What is the attendance of CS23B005 in CS201, and does it meet the attendance rule in the handbook?"
```
The agent fetches the record from the API, searches the policy for the rule,
calculates the percentage, and then compares the two.
