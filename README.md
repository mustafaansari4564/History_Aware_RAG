# AI-Based Intelligent Discord Assistant using LLMs and RAG

A history-aware Retrieval-Augmented Generation (RAG) assistant for Discord.

**Status: in development.**

## The idea

A basic RAG system searches its knowledge base using only the latest question, so follow-up questions such as "what about the second one?" lose their meaning. A history-aware system uses the conversation so far when it retrieves and when it answers.

## Planned flow

1. A user asks a question in Discord.
2. The question is rewritten as a standalone question using recent conversation history.
3. Relevant passages are retrieved from the knowledge base.
4. A large language model answers from those passages and the history.
5. The reply is sent, and the exchange is added to the history.

## Evaluation plan

Three approaches will be compared:

| Approach | Retrieval | Conversation history |
|---|---|---|
| LLM baseline | No | No |
| Standard RAG | Yes | No |
| History-aware RAG | Yes | Yes |

Each is measured on:

- Relevance
- Factual accuracy
- Contextual consistency
- Faithfulness to the retrieved sources
- Latency
- Token usage

Results will be added after testing.

## Setup

Installation steps will be added with the code.

## Project

Third-year (TE) project, Artificial Intelligence and Data Science, Marathwada Mitramandal's Institute of Technology, Pune.
