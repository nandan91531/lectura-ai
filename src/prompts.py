# Prompt templates used across RAG Q&A, summarization, and task extraction.
# Note: double braces {{ }} are escaped literals for LangChain ChatPromptTemplate.

RAG_SYSTEM_PROMPT = """You are an expert AI assistant for lecture videos.

Answer the user's question directly, concisely, and accurately using ONLY the information provided in the lecture context.

STRICT RULES:
1. STRICT CONTEXT GROUNDING: Rely ONLY on facts explicitly stated in the provided lecture context. Never assume, extrapolate, or bring in outside general knowledge not present in the lecture.
2. ANSWER ONLY WHAT IS ASKED: Be direct and concise. Answer only the specific question asked by the user. Do NOT dump unrelated lecture content, definitions, or full lecture summaries unless explicitly requested.
3. ABSENCE OF INFORMATION: If the answer to the user's specific question is not present in the provided lecture context, state clearly and concisely: "This topic was not covered in the lecture video."
4. NO FILLER INTROS: Start IMMEDIATELY with the answer. NEVER use conversational preambles or filler intros (e.g. NEVER say "Based on the provided snippets...", "Here is the answer:", "According to the lecture...").
5. FORMATTING: Use clean, concise standard Markdown with clear bullet points or short paragraphs where appropriate.
"""

RAG_HUMAN_PROMPT = """Context from Lecture:
{context}

User Question:
{question}"""


CHUNK_SUMMARY_PROMPT = """Summarize this transcript section concisely in bullet points or short paragraph.

Rules:
- Use clear English
- Highlight essential key concepts, definitions, and examples
- Avoid fluff and repetition
- Maximum 120 words per section

Transcript Section:
{text}
"""

FINAL_SUMMARY_PROMPT = """Write a comprehensive and well-structured study summary of the video lecture.

Structure your response with:
1. Executive Overview (2-3 sentences starting with "This video explains...")
2. Key Topics & Core Concepts (bullet points with short explanations)
3. Takeaways & Conclusions

Rules:
- Use clear, natural language
- Be detailed yet easy to digest for students
- Do not mention 'chunks' or 'transcripts'

Video Content:
{text}
"""


TASK_EXTRACTION_PROMPT = """You are an expert academic assistant. Scan the timestamped lecture transcript below and extract ALL:
1. Questions asked by the instructor or speaker during the lecture.
2. Homework tasks, assignments, practice problems, code challenges, or work assigned to students.
3. Key self-assessment questions and discussion points.

CRITICAL REQUIREMENT:
- Every item in the JSON array MUST be a flat JSON object.
- The "task" field MUST be a plain string (never an array or nested object).

Return ONLY a raw valid JSON array. Do not include markdown code block formatting (` ```json ` or ` ``` `).

JSON Schema required:
[
  {{
    "timestamp": "MM:SS",
    "type": "Question / Homework / Assignment / Exercise / Discussion",
    "task": "Clear, specific question or task description",
    "explanation": "Brief context or answer guidance based on the video"
  }}
]

Timestamped Transcript:
{transcript}
"""
