import subprocess
import re
import os

LLAMA_EXE = r"C:\llama.cpp\llama-cli.exe"
MODEL = r"C:\llama.cpp\models\llava.gguf"
MMPROJ = r"C:\llama.cpp\models\llava-mmproj.gguf"

def clean_output(text: str) -> str:
    text = re.sub(
        r"(Could you please provide|However, I don't see|I'd be happy|Once I have that).*",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    if ">" in text:
        text = text.split(">")[-1]

    text = re.sub(r"\[.*?\]", "", text, flags=re.DOTALL)

    for junk in ["Loading model...", "Exiting...", "Answer:", "Context:"]:
        text = text.replace(junk, "")

    return text.strip()

def image_qa(image_path: str, question: str) -> str:
    image_path = os.path.abspath(image_path)

    cmd = [
        LLAMA_EXE,
        "-m", MODEL,
        "--mmproj", MMPROJ,
        "--image", image_path,
        "-p", question,
        "--ctx-size", "3072",
        "--n-predict", "64",
        "--temp", "0.2",
        "--single-turn",
        "--simple-io"
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=600
    )

    if result.returncode != 0:
        return "VISION MODEL ERROR:\n" + result.stderr

    return clean_output(result.stdout)
