# Assistente IA local

Chat web em Next.js com streaming de respostas, sessões independentes e modelos locais executados pelo [Ollama](https://ollama.com/). A API permanece em Flask.

## Stack

- **Interface:** Next.js App Router, React e TypeScript
- **API:** Flask em Python
- **Inferência:** Ollama em `OLLAMA_URL`
- **Persistência local:** LocalStorage do navegador

## Executar localmente

Requisitos: Python 3.9+, Node.js 20.9+ e Ollama instalado.

1. Inicie o Ollama e baixe um modelo, por exemplo:

   ```bash
   ollama pull qwen2.5:0.5b
   ```

2. Em um terminal, instale as dependências Python e inicie a API:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env
   python app.py
   ```

3. Em outro terminal, inicie a interface:

   ```bash
   npm install
   npm run dev
   ```

4. Acesse <http://localhost:3000>.

Configure `OLLAMA_URL`, `OLLAMA_MODEL` e `PORT` no arquivo `.env` da API. Por padrão, o Next.js encaminha `/api/*` para `http://127.0.0.1:5000`; configure `FLASK_API_URL` se a API estiver em outro endereço. A interface permite trocar o modelo por sessão; sessões, instruções de sistema e preferências são salvas no navegador. Respostas são transmitidas token a token, renderizadas com suporte básico a Markdown/código e podem ser interrompidas pelo botão **Parar**. A lista de conversas envia as últimas 20 mensagens como contexto.

## Ensinar um especialista local

Em **Ensinar esta conversa**, adicione de 3 a 20 pares de pergunta e resposta e inicie o treinamento manual. Os exemplos e as instruções daquela conversa são usados em um fine-tuning LoRA; ao terminar, o modelo é importado no Ollama e selecionado automaticamente naquela conversa. O fluxo aceita Qwen 2.5 até 7B e Llama 3.2 1B/3B. É necessário ter uma GPU NVIDIA com CUDA, espaço em disco e memória RAM suficientes. O treinamento é opcional e não é executado durante a instalação normal do projeto.

Instale primeiro o [PyTorch com a versão CUDA apropriada ao seu sistema](https://pytorch.org/get-started/locally/) e depois as dependências opcionais:

```bash
pip install -r requirements-training.txt
```

Baixe no Ollama o modelo base que será selecionado no chat. Para treinar Llama, aceite a licença do modelo correspondente no Hugging Face, crie um token de leitura e configure `HF_TOKEN` somente no arquivo `.env` local da API. Nunca inclua esse segredo no código ou no chat. O adapter é mesclado com os pesos base e importado no Ollama; os arquivos temporários do treino são removidos depois da importação.

## Testes

```bash
python -m unittest discover -v
npm run build
```

## Estrutura

```text
app/
  chat.tsx              Interface interativa do chat
  globals.css           Estilos globais da interface
  layout.tsx            Layout raiz e metadados
  page.tsx              Rota inicial
chatapp/
  app.py                Rotas e validação da API
  config.py             Configuração carregada do .env
  ollama.py             Adaptador para a API local do Ollama
tests/
  test_app.py           Rotas, validação e streaming SSE
  test_ollama.py        Adaptador de modelos e tokens
next.config.ts          Proxy da API Flask
app.py                  Inicializador da API
requirements.txt        Dependências Python
requirements-training.txt Dependências opcionais para fine-tuning
```