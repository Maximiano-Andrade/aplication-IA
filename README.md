# Assistente IA local

Chat web em Python com streaming de respostas, sessões independentes e modelos locais executados pelo [Ollama](https://ollama.com/).

## Stack

- **Interface:** HTML, CSS e JavaScript
- **API:** Flask em Python
- **Inferência:** Ollama em `OLLAMA_URL`
- **Persistência local:** LocalStorage do navegador

## Executar localmente

Requisitos: Python 3.9+ e Ollama instalado.

1. Inicie o Ollama e baixe um modelo, por exemplo:

   ```bash
   ollama pull qwen2.5:0.5b
   ```

2. Instale as dependências e inicie a aplicação:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env
   python app.py
   ```

3. Acesse <http://127.0.0.1:5000>.

Configure `OLLAMA_URL`, `OLLAMA_MODEL` e `PORT` no arquivo `.env`. A interface permite trocar o modelo por sessão; as sessões, instruções de sistema e preferências são salvas localmente no navegador. Respostas são transmitidas token a token, renderizadas com suporte básico a Markdown/código e podem ser interrompidas pelo botão **Parar**. A lista de conversas envia as últimas 20 mensagens como contexto.

O ícone de exclusão usa Lucide (`lucide-static`) e é servido como arquivo local, sem CDN.

## Testes

```bash
python -m unittest discover -v
```

## Estrutura

```text
chatapp/
  app.py               Rotas e validação da API
  config.py            Configuração carregada do .env
  ollama.py            Adaptador para a API local do Ollama
  static/              JavaScript e estilos do dashboard
  templates/           Interface do chat
tests/
  test_app.py          Rotas, validação e streaming SSE
  test_ollama.py       Adaptador de modelos e tokens
app.py                 Inicializador da aplicação
requirements.txt       Dependências
.env.example           Exemplo de configuração local
package.json           Dependência de desenvolvimento para ícones Lucide
```