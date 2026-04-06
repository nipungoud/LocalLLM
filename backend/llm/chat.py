import subprocess
import re

LLAMA_PATH = r"C:\llama.cpp\llama-cli.exe"
MODEL_PATH = r"C:\llama.cpp\models\llama3.2.gguf"

BASE_CMD = [
    LLAMA_PATH,
    "-m", MODEL_PATH,
    "--ctx-size", "2048",
    "--threads", "8",
    "--temp", "0.7",
    "--n-predict", "256",
    "--single-turn",
    "--simple-io"
]


def build_prompt(user_query: str, context: str = "") -> str:
    return f"""You are a helpful assistant.
Answer only the user's question clearly and directly.
Do NOT repeat the context.
Do NOT repeat the question.
Do NOT say "Based on the context" or "Answer using the context".

Context:
{context}

User Question:
{user_query}

Assistant:
"""


def extract_answer(output: str) -> str:
    # Normalize
    output = output.replace("\r", "").strip()

    # Remove common junk
    output = re.sub(r"\[.*?\]", "", output, flags=re.DOTALL)  # remove [123 ms]
    output = output.replace("Loading model...", "")
    output = output.replace("Exiting...", "")

    # Keep only content after "Assistant:"
    if "Assistant:" in output:
        output = output.split("Assistant:")[-1]

    # Remove accidental echo sections
    patterns_to_remove = [
        r"(?is)^.*?Context:\s*",
        r"(?is)^.*?User Question:\s*",
        r"(?is)^.*?Answer using the context:\s*",
    ]

    for pattern in patterns_to_remove:
        output = re.sub(pattern, "", output)

    # If model still echoes everything, try taking only after last blank-line chunk
    parts = [p.strip() for p in output.split("\n\n") if p.strip()]
    if len(parts) > 1:
        output = parts[-1]

    return output.strip()


def chat(user_query: str, context: str = "") -> str:
    prompt = build_prompt(user_query, context)

    result = subprocess.run(
        BASE_CMD + ["-p", prompt],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="ignore"
    )

    if result.returncode != 0:
        return "LLAMA ERROR:\n" + result.stderr

    return extract_answer(result.stdout)