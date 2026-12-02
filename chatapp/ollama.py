import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import OLLAMA_URL


def stream_response(messages, model, system_prompt=""):
    if system_prompt:
        messages = [{"role": "system", "content": system_prompt}, *messages]
    payload = json.dumps(
        {"model": model, "messages": messages, "stream": True}
    ).encode("utf-8")
    ollama_request = Request(
        f"{OLLAMA_URL.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(ollama_request, timeout=120) as response:
            for line in response:
                if not line.strip():
                    continue
                try:
                    result = json.loads(line.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError) as error:
                    raise RuntimeError("O Ollama retornou um evento inválido.") from error

                if not isinstance(result, dict):
                    raise RuntimeError("O Ollama retornou um evento inválido.")
                if "error" in result:
                    raise RuntimeError(
                        "Ollama não conseguiu iniciar a geração. Verifique o modelo selecionado."
                    )

                message = result.get("message")
                token = message.get("content") if isinstance(message, dict) else None
                if isinstance(token, str) and token:
                    yield token
                if result.get("done"):
                    return
    except HTTPError as error:
        raise RuntimeError(
            f"Ollama recusou a solicitação (HTTP {error.code}). Verifique o modelo selecionado."
        ) from error
    except OSError as error:
        raise RuntimeError(
            "Não foi possível conectar ao Ollama. Verifique se ele está em execução."
        ) from error


def list_models():
    models_request = Request(f"{OLLAMA_URL.rstrip('/')}/api/tags")
    try:
        with urlopen(models_request, timeout=10) as response:
            result = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(
            f"Ollama recusou a solicitação (HTTP {error.code})."
        ) from error
    except OSError as error:
        raise RuntimeError(
            "Não foi possível conectar ao Ollama. Verifique se ele está em execução."
        ) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError("O Ollama retornou uma resposta inválida.") from error

    if not isinstance(result, dict) or not isinstance(result.get("models"), list):
        raise RuntimeError("O Ollama retornou uma lista de modelos inválida.")
    return [
        model["name"]
        for model in result["models"]
        if isinstance(model, dict) and isinstance(model.get("name"), str)
    ]
