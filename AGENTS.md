# AGENTS.md

## Project
This repository builds a local Second Brain Agent for Obsidian.

## Goal
Import ChatGPT and Claude conversations, normalize them, summarize/classify them with a cloud LLM API, and write Markdown notes into an Obsidian vault.

## Constraints
- Do not require a local LLM.
- Do not scrape ChatGPT or Claude web UI.
- Do not hardcode API keys.
- Do not write outside configured project and Obsidian directories.
- Do not delete raw chat files.
- Do not automatically modify final permanent notes.
- Use direct Markdown file writing for MVP.
- Keep all operations idempotent.

## Preferred Stack
- Python 3.11+
- pathlib
- pydantic or dataclasses
- python-frontmatter
- pyyaml
- python-dotenv
- pytest
- OpenAI API through provider abstraction

## Test Rule
Before marking a story as passing:
- Add or update tests.
- Run pytest.
- Update progress.txt.
- Commit meaningful changes.

## MVP Scope
1. ChatGPT export importer
2. Claude export importer
3. Normalized conversation schema
4. Obsidian raw note writer
5. Cloud LLM summarizer
6. Classification and tagging
7. Action item extraction
8. Import manifest to prevent duplicates
