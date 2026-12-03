import json
import re

from flask import (
    Flask,
    Response,
    jsonify,
    request,
    stream_with_context,
)
from werkzeug.exceptions import RequestEntityTooLarge

from .config import OLLAMA_MODEL
from .ollama import list_models, stream_response
from .training import (
    TrainingConflict,
    TrainingRequestError,
    get_training_job,
    resolve_base_model,
    start_training,
)


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 512 * 1024

MAX_PROMPT_LENGTH = 4000
MAX_CONTEXT_MESSAGES = 20
MAX_SYSTEM_PROMPT_LENGTH = 4000
MODEL_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}\Z")


@app.errorhandler(RequestEntityTooLarge)
def request_too_large(_error):
    return jsonify(error="A requisição excede o limite permitido."), 413


@app.get("/api/models")
def models():
    try:
        available_models = list_models()
        return jsonify(
            models=available_models,
            trainable_models=[
                model for model in available_models if resolve_base_model(model)
            ],
            default_model=OLLAMA_MODEL,
        )
    except RuntimeError as error:
        app.logger.warning("Falha ao consultar modelos locais: %s", error)
        return jsonify(error=str(error)), 503


@app.post("/api/training")
def create_training_job():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Envie os dados de treinamento em formato JSON."), 400

    try:
        job = start_training(
            session_id=data.get("session_id"),
            model=data.get("model"),
            system_prompt=data.get("system_prompt", ""),
            examples=data.get("examples"),
        )
    except TrainingConflict as error:
        return jsonify(error=str(error)), 409
    except TrainingRequestError as error:
        return jsonify(error=str(error)), 400
    except RuntimeError as error:
        app.logger.warning("Não foi possível iniciar o treinamento: %s", error)
        return jsonify(error=str(error)), 503
    return jsonify(job), 202


@app.get("/api/training/jobs/<job_id>")
def training_job(job_id):
    job = get_training_job(job_id)
    if job is None:
        return jsonify(error="Treinamento não encontrado."), 404
    return jsonify(job)


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Envie uma mensagem em formato JSON."), 400

    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        return jsonify(error="Envie pelo menos uma mensagem."), 400
    if len(messages) > MAX_CONTEXT_MESSAGES:
        return jsonify(error="O contexto da conversa excedeu o limite."), 400

    model = data.get("model", OLLAMA_MODEL)
    if not isinstance(model, str) or not MODEL_NAME_PATTERN.fullmatch(model):
        return jsonify(error="O modelo selecionado é inválido."), 400

    system_prompt = data.get("system_prompt", "")
    if not isinstance(system_prompt, str) or len(system_prompt) > MAX_SYSTEM_PROMPT_LENGTH:
        return jsonify(error="As instruções devem ter no máximo 4000 caracteres."), 400

    validated_messages = []
    for message in messages:
        if not isinstance(message, dict):
            return jsonify(error="A conversa contém uma mensagem inválida."), 400
        role = message.get("role")
        if not isinstance(role, str) or role not in {"user", "assistant"}:
            return jsonify(error="A conversa contém uma mensagem inválida."), 400

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            return jsonify(error="As mensagens não podem estar vazias."), 400
        if len(content) > MAX_PROMPT_LENGTH:
            return jsonify(
                error=f"As mensagens devem ter no máximo {MAX_PROMPT_LENGTH} caracteres."
            ), 400
        validated_messages.append({"role": role, "content": content.strip()})

    if validated_messages[-1]["role"] != "user":
        return jsonify(error="A última mensagem deve ser do usuário."), 400

    def generate_events():
        token_stream = stream_response(
            validated_messages, model, system_prompt.strip()
        )
        try:
            for token in token_stream:
                event = {"type": "token", "content": token}
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except RuntimeError as error:
            app.logger.warning("Falha ao gerar resposta: %s", error)
            event = {"type": "error", "error": str(error)}
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        else:
            yield 'data: {"type":"done"}\n\n'
        finally:
            token_stream.close()

    return Response(
        stream_with_context(generate_events()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )
