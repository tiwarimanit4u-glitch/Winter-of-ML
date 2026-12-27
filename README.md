# ![Winter of ML](winter-of-ml.png)

Winter of ML is a machine learning program organized by **The Programming Club (TPC) at IIITDM Jabalpur**. It offered three tracks: Generative AI (GenAI), Computer Vision (CV), and Reinforcement Learning (RL).

This repository follows the **GenAI track**, which explored how large language models process text, how retrieval-augmented generation (RAG) adds relevant information to a prompt, and how agents use external tools.

The weekly projects include three implementations from scratch, a neural network with manual backpropagation, multi-head attention, and a calculator agent with its own tool-calling loop.

## Week 1 - Neural networks and attention

| Notebook | Implementation |
| --- | --- |
| [mlp.ipynb](Week%201/mlp.ipynb) | A multilayer perceptron built from scratch in NumPy. Implements the forward pass, ReLU, mean squared error, and backpropagation. A numerical gradient check tests the derivative of one weight. |
| [fashionmnist.ipynb](Week%201/fashionmnist.ipynb) | A two-hidden-layer PyTorch classifier for 10 clothing categories. Two 20-epoch runs compare training loss and test accuracy across optimizers. |
| [multi_head_attention.ipynb](Week%201/multi_head_attention.ipynb) | A two-head attention layer built from scratch. It projects inputs into queries, keys, and values, computes scaled dot-product attention per head, then combines the outputs. |

With identical weights, the custom implementation and PyTorch’s `nn.MultiheadAttention` differed by at most **3 × 10⁻⁸** in the recorded run.

## Week 2 - Word embeddings and sentiment analysis

### Word embeddings

[**word2vec.ipynb**](Week%202/word2vec.ipynb) trains 100-dimensional word embeddings with Gensim on tokenized text from a collection of books. Nearest-neighbor searches reveal words that appear in similar contexts. PCA projects the embeddings into three dimensions for visualization.

### IMDb sentiment classification

How much does reading words in sequence improve sentiment classification? Four notebooks compare models on the same 80/20 split of IMDb reviews with seed 42.

| Approach | Method | Test accuracy |
| --- | --- | ---: |
| [TF-IDF + logistic regression](Week%202/IMDB-Bow_tf-idf.ipynb) | A linear classifier trained on TF-IDF features extracted from the training reviews. | 89.63% |
| [LSTM](Week%202/IMDB-LSTM.ipynb) | A vocabulary and padding pipeline built from scratch, followed by a PyTorch LSTM that predicts sentiment from its final hidden state. | **90.34%** |
| [Pretrained DistilBERT](Week%202/hf_pipeline.ipynb) | A model fine-tuned on SST-2 and evaluated directly on IMDb reviews. | 88.86% |
| [Zero-shot classification](Week%202/zero_shot_classification.ipynb) | A natural language inference model that scores positive and negative sentiment hypotheses. | 71.76% |

The LSTM finished **0.71 percentage points** ahead of the TF-IDF baseline. Both trained on IMDb reviews. The other two models received no additional training on IMDb.

The Hugging Face notebook also covers **named entity recognition** and **text summarization**.

## Week 3 - Local LLMs and conversation memory

Can a model recall a name supplied in a separate request? This experiment explores how a chatbot keeps track of a conversation across turns and restarts.

- **[experiment.ipynb](Week%203/experiment.ipynb)** - Runs Llama 3.2 3B locally through Ollama, explores message roles and temperature, and builds an anime recommendation chatbot.
- **[memory.json](Week%203/memory.json)** - Stores the full conversation history so the chatbot can reload earlier messages on startup.

The chatbot saves the complete history to disk but sends only the system prompt and the **seven most recent messages** with each request.

## Week 5 - Tool-using AI agents

Both agents run **Qwen2.5-Coder 3B** locally through Ollama and accept questions in the terminal.

### [my_agent.py](Week%205/my_agent.py) - Calculator agent from scratch

A custom Python loop handles each step of a calculation.

1. `call_llm()` sends the prompt and messages to Ollama’s `/api/chat` endpoint.
2. `run_agent()` parses the model’s JSON response and passes the requested operation and operands to `calculator()`.
3. The loop adds the calculator result to the conversation as an observation. The model can then request another operation or return `final_answer`.

**Worked example** - `(15 + 5) / 4`

| Step | Model action | Result |
| --- | --- | ---: |
| 1 | Add 15 and 5 | 20 |
| 2 | Divide the previous result by 4 | 5 |
| 3 | Return `final_answer` | **5** |

The script passes the last answer into the next request as `previous_answer`, so a follow-up like “multiply it by 3” can reuse the value 5.

### [smol_agent.py](Week%205/smol_agent.py) - Calculator and web search

Hugging Face’s `CodeAgent` manages the execution loop with a limit of **five steps per query**. `OpenAIServerModel` connects to Ollama’s OpenAI-compatible endpoint. Two custom functions use the `@tool` decorator.

| Tool | Function |
| --- | --- |
| `calculator(a, b, operation)` | Performs addition, subtraction, multiplication, and division. Handles division by zero. |
| `web_search(query)` | Searches DuckDuckGo through `DDGS` and returns text snippets from up to three results. |

## Running the projects

**Notebooks** - Open each notebook from its week folder so relative paths resolve correctly. For the LSTM notebook, attach the IMDb dataset on Kaggle or replace the Kaggle file lookup and missing-file check with `csv_path = Path("IMDB Dataset.csv")` when running from Week 2.

**Local models** - Start Ollama and pull the model for the relevant week.

```bash
# Week 3
ollama pull llama3.2:3b

# Week 5
ollama pull qwen2.5-coder:3b
```

**Agents** - The manual agent uses `requests`. The framework version uses `smolagents` and `duckduckgo_search`. From the repository root, run either script and type `exit` to end the session.

```bash
python "Week 5/my_agent.py"
python "Week 5/smol_agent.py"
```
