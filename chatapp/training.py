import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path

from .config import OLLAMA_URL
from .ollama import list_models


logger = logging.getLogger(__name__)
MIN_EXAMPLES = 3
MAX_EXAMPLES = 20
MAX_FIELD_LENGTH = 4000
MAX_TOTAL_CHARACTERS = 100_000
TRAINING_ROOT = Path.home() / ".assistente-ia" / "training"
_JOB_LOCK = threading.Lock()
_JOBS = {}
_ACTIVE_JOB_ID = None

_QWEN_SIZES = {"0.5b", "1.5b", "3b", "7b"}
_LLAMA_MODELS = {
    ("llama3.2", "1b"): "meta-llama/Llama-3.2-1B-Instruct",
    ("llama3.2", "3b"): "meta-llama/Llama-3.2-3B-Instruct",
    ("llama3.2", "latest"): "meta-llama/Llama-3.2-3B-Instruct",
}
_MODEL_SIZE = re.compile(r"^(0\.5b|1\.5b|3b|7b|1b)(?:[-_].*)?$")


class TrainingRequestError(ValueError):
    pass


class TrainingConflict(RuntimeError):
    pass


def resolve_base_model(model):
    if not isinstance(model, str):
        return None
    family, separator, tag = model.lower().partition(":")
    if not separator:
        tag = "latest"

    if family == "qwen2.5":
        match = _MODEL_SIZE.fullmatch(tag)
        size = match.group(1) if match else None
        if size in _QWEN_SIZES:
            return f"Qwen/Qwen2.5-{size.upper()}-Instruct"
    return _LLAMA_MODELS.get((family, tag))


def validate_examples(examples, system_prompt=""):
    if not isinstance(system_prompt, str) or len(system_prompt) > MAX_FIELD_LENGTH:
        raise TrainingRequestError("As instruções devem ter no máximo 4000 caracteres.")
    if not isinstance(examples, list) or not MIN_EXAMPLES <= len(examples) <= MAX_EXAMPLES:
        raise TrainingRequestError(
            f"Adicione entre {MIN_EXAMPLES} e {MAX_EXAMPLES} exemplos antes de treinar."
        )

    validated = []
    total_characters = len(system_prompt)
    for example in examples:
        if not isinstance(example, dict):
            raise TrainingRequestError("Um exemplo de treinamento está inválido.")
        question = example.get("question")
        answer = example.get("answer")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise TrainingRequestError("Cada exemplo precisa de pergunta e resposta.")
        question = question.strip()
        answer = answer.strip()
        if not question or not answer:
            raise TrainingRequestError("Perguntas e respostas não podem ficar vazias.")
        if len(question) > MAX_FIELD_LENGTH or len(answer) > MAX_FIELD_LENGTH:
            raise TrainingRequestError("Cada pergunta e resposta deve ter até 4000 caracteres.")
        total_characters += len(question) + len(answer)
        validated.append({"question": question, "answer": answer})

    if total_characters > MAX_TOTAL_CHARACTERS:
        raise TrainingRequestError("Os exemplos excedem o limite total de texto.")
    return validated


def start_training(session_id, model, system_prompt, examples):
    global _ACTIVE_JOB_ID
    try:
        parsed_session_id = uuid.UUID(session_id)
    except (ValueError, TypeError, AttributeError) as error:
        raise TrainingRequestError("A conversa selecionada é inválida.") from error

    base_model = resolve_base_model(model)
    if not base_model:
        raise TrainingRequestError(
            "O treinamento está disponível apenas para Qwen 2.5 (até 7B) e Llama 3.2."
        )

    validated = validate_examples(examples, system_prompt)
    if model not in list_models():
        raise TrainingRequestError("O modelo selecionado não está instalado no Ollama.")
    if base_model.startswith("meta-llama/") and not os.getenv("HF_TOKEN"):
        raise TrainingRequestError(
            "Configure HF_TOKEN no .env local após aceitar o acesso aos pesos do Llama."
        )
    if not shutil.which("ollama"):
        raise RuntimeError("O comando Ollama não foi encontrado neste computador.")

    job_id = str(uuid.uuid4())
    expert_name = f"especialista-{parsed_session_id.hex[:8]}"
    with _JOB_LOCK:
        if _ACTIVE_JOB_ID is not None:
            raise TrainingConflict("Outro treinamento já está usando a GPU.")
        _JOBS[job_id] = {
            "id": job_id,
            "status": "queued",
            "model": None,
            "error": None,
        }
        _prune_jobs()
        _ACTIVE_JOB_ID = job_id

    worker = threading.Thread(
        target=_run_training,
        args=(job_id, expert_name, model, base_model, system_prompt, validated),
        name=f"model-training-{job_id[:8]}",
        daemon=True,
    )
    worker.start()
    return {"id": job_id, "status": "queued", "model": expert_name}


def get_training_job(job_id):
    with _JOB_LOCK:
        job = _JOBS.get(job_id)
        return dict(job) if job else None


def _prune_jobs():
    completed_ids = [
        job_id
        for job_id, job in _JOBS.items()
        if job["status"] in {"completed", "failed"}
    ]
    for job_id in completed_ids[:-19]:
        _JOBS.pop(job_id, None)


def _run_training(job_id, expert_name, ollama_model, base_model, system_prompt, examples):
    global _ACTIVE_JOB_ID
    with _JOB_LOCK:
        _JOBS[job_id]["status"] = "running"

    try:
        TRAINING_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f"{job_id}-", dir=TRAINING_ROOT
        ) as temporary_directory:
            workdir = Path(temporary_directory)
            environment = os.environ.copy()
            environment["OLLAMA_HOST"] = OLLAMA_URL
            _unload_selected_model(ollama_model, environment)

            dataset_path = workdir / "examples.json"
            dataset_path.write_text(
                json.dumps(
                    {"system_prompt": system_prompt, "examples": examples},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            training_log = workdir / "training.log"
            command = [
                sys.executable,
                "-m",
                "chatapp.train_model",
                "--base-model",
                base_model,
                "--dataset",
                str(dataset_path),
                "--output-dir",
                str(workdir / "output"),
            ]
            with training_log.open("w", encoding="utf-8") as log_file:
                result = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parents[1],
                    env=environment,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                    text=True,
                )
            if result.returncode:
                raise RuntimeError(
                    f"Falha no fine-tuning: {_read_log_tail(training_log)}"
                )

            model_directory = workdir / "output" / "merged"
            modelfile = workdir / "Modelfile"
            modelfile.write_text(
                f"FROM {model_directory.resolve()}\n", encoding="utf-8"
            )
            create_log = workdir / "ollama-create.log"
            with create_log.open("w", encoding="utf-8") as log_file:
                result = subprocess.run(
                    ["ollama", "create", expert_name, "-f", str(modelfile)],
                    env=environment,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    check=False,
                    text=True,
                )
            if result.returncode:
                raise RuntimeError(
                    f"O Ollama não conseguiu importar o especialista: "
                    f"{_read_log_tail(create_log)}"
                )

        with _JOB_LOCK:
            _JOBS[job_id].update(
                status="completed", model=expert_name, error=None
            )
    except Exception as error:
        logger.exception("Falha no treinamento do job %s", job_id)
        with _JOB_LOCK:
            _JOBS[job_id].update(status="failed", error=str(error))
    finally:
        with _JOB_LOCK:
            _ACTIVE_JOB_ID = None


def _read_log_tail(path):
    try:
        with path.open(encoding="utf-8", errors="replace") as log_file:
            return (
                "".join(log_file.readlines()[-20:]).strip()[-2000:]
                or "erro sem detalhes"
            )
    except OSError:
        return "não foi possível ler o log do treinamento"


def _unload_selected_model(model, environment):
    result = subprocess.run(
        ["ollama", "ps"],
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"Não foi possível verificar os modelos carregados no Ollama: "
            f"{result.stderr.strip() or 'erro sem detalhes'}"
        )

    if not any(
        line.split() and line.split()[0] == model
        for line in result.stdout.splitlines()[1:]
    ):
        return

    result = subprocess.run(
        ["ollama", "stop", model],
        env=environment,
        capture_output=True,
        check=False,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            f"Não foi possível liberar a memória do modelo no Ollama: "
            f"{result.stderr.strip() or 'erro sem detalhes'}"
        )
