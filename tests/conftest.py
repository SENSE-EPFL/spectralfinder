"""The tests never download anything: they only use the line lists already cached in data/.
Therefore, we switch HITRAN_OFFLINE on before hitran_tool is imported (it reads it once)."""
import os

os.environ["HITRAN_OFFLINE"] = "1"
