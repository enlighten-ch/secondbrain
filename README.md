# Secondbrain Agent

Import AI conversations (ChatGPT, Claude) into your Obsidian vault as structured Markdown notes with AI-generated summaries, keyword search, knowledge synthesis, and durable agent memory.

## Table of Contents

- [Setup](#setup)
- [ChatGPT Import Workflow](#chatgpt-import-workflow)
- [Claude Import Workflow](#claude-import-workflow)
- [Processing and Summarization](#processing-and-summarization)
- [Project/Area Linking and Category Feedback](#projectarea-linking-and-category-feedback)
- [Privacy and Needs\_Review Behavior](#privacy-and-needs_review-behavior)
- [Search and Synthesize](#search-and-synthesize)
- [Permanent Note Candidates](#permanent-note-candidates)
- [Agent Memory Files](#agent-memory-files-memorymd-usermd-skillsmd)
- [Inspecting Logs and Reports](#inspecting-logs-and-reports)
- [Recommended Ralph Loop Usage and Safety Checks](#recommended-ralph-loop-usage-and-safety-checks)
- [Development](#development)

---

## Setup

### Prerequisites

- Python 3.11+
- An Obsidian vault
- A remote OpenAI-compatible LLM endpoint, remote Ollama endpoint, local Ollama, or OpenAI API key depending on `llm.provider`
- Optional Anthropic Claude API key for category escalation and policy review

### Install

```bash
pip install -e ".[dev]"
```

### Configure

```bash
cp config.example.yaml config.yaml
cp .env.example .env
```

Edit `config.yaml` to point at your Obsidian vault and imports directory. The default processor is `llm.provider: openai_compatible`, which calls an OpenAI-compatible `/v1/chat/completions` endpoint.

For the SSH tunnel setup documented in Obsidian under `10_Projects/secondbrain/ssh/SSH Tunnel을 이용한 원격 LLM Server 연결.md`, keep the remote Ollama server private and expose it locally as:

```text
http://127.0.0.1:11435/v1
```

Set endpoint, model, timeout, and token limits in `config.yaml`. If the endpoint requires a token, set only `REMOTE_LLM_API_KEY` in `.env` or the shell environment.

Example remote LLM config:

```yaml
llm:
  provider: "openai_compatible"
  base_url: "http://127.0.0.1:11435/v1"
  model: "mistral-small3.2:24b"
  temperature: 0.2
  timeout_seconds: 300
  max_output_tokens: 2048
```

Secret environment variable:

```bash
export REMOTE_LLM_API_KEY="..."  # only if required by the server
```

For Claude escalation and policy review, set the Anthropic key only in `.env` or the shell environment. Configure the Claude model in `classification.escalation.model` in `config.yaml`.

```bash
export ANTHROPIC_API_KEY="..."
```

---

## ChatGPT Import Workflow

1. **Export your ChatGPT history** from [Settings → Data Controls → Export data](https://help.openai.com/en/articles/7260999-how-do-i-export-my-chatgpt-history-and-data). You will receive a ZIP file containing `conversations.json`.

2. **Copy the export file** into the directory configured as `importer.imports_dir` in `config.yaml` (default: `./imports`). The file must be named `conversations.json` or be inside an extracted ZIP folder.

3. **Preview the import** (optional):

   ```bash
   secondbrain import --dry-run
   ```

   This shows which conversations would be imported and their planned output paths without writing any files.

4. **Run the import**:

   ```bash
   secondbrain import
   ```

   Each conversation is written as a Markdown raw note to `obsidian.raw_notes_dir` (default: `imports/raw` inside your vault). An import manifest at `importer.manifest_path` prevents duplicate imports — re-running `import` with the same export file is safe.

5. **Generate summaries**:

   ```bash
   secondbrain-agent process --limit 5 --dry-run
   secondbrain-agent process --limit 5
   ```

   See [Processing and Summarization](#processing-and-summarization) for details.

---

## Claude Import Workflow

1. **Export your Claude conversation history** from [Claude Settings → Account → Export data](https://claude.ai/settings). You will receive a JSON export file.

2. **Copy the export file** into `importer.imports_dir`. The importer auto-detects Claude exports by their JSON structure.

3. **Preview the import** (optional):

   ```bash
   secondbrain import --dry-run
   ```

4. **Run the import**:

   ```bash
   secondbrain import
   ```

   Claude conversations are normalized into the same schema as ChatGPT conversations and written as raw Markdown notes with YAML frontmatter to `obsidian.raw_notes_dir`. The import manifest prevents duplicates across repeated runs.

5. **Generate summaries**:

   ```bash
   secondbrain-agent process --limit 5 --dry-run
   secondbrain-agent process --limit 5
   ```

---

## Processing and Summarization

The `process` command reads Markdown raw chat notes from `obsidian.raw_notes_dir`, selects notes with `type: ai-chat-raw` and `status: unprocessed`, calls the configured LLM provider to generate summaries, action items, and classifications, then writes summary notes to `obsidian.summary_notes_dir`. With `llm.provider: openai_compatible`, the actual LLM call goes to the configured OpenAI-compatible endpoint, typically the local SSH tunnel endpoint. `--dry-run` never calls the LLM.

Recommended vault layout:

```text
Obsidian/SecondBrain/
  00_Inbox/AI_Chats/Raw/
    ChatGPT/
    Claude/
    Codex/
    Ralph/
  30_Resources/AI_Chat_Summaries/
```

### Preview without writing files

```bash
secondbrain-agent process --limit 5 --dry-run
```

Dry-run shows up to five unprocessed raw notes that would be processed, their sensitivity labels, and the planned output filenames without calling the LLM or modifying any vault files.

### Run summarization

```bash
secondbrain-agent process --limit 5
```

For each unprocessed raw note:

- **Privacy check**: If the conversation triggers sensitivity detection and `privacy.skip_if_sensitive: true` is set, a [Needs_Review](#privacy-and-needs_review-behavior) note is written instead of a summary.
- **Summarization**: The LLM generates a Korean-section summary note with: 핵심 요약, 중요한 인사이트, 실행할 일, 프로젝트 연결, 장기 지식 후보, Permanent Note 후보. Long-term knowledge and permanent note candidate sections are prompted to be self-contained so they can be reused without reopening the raw note.
- **Progress**: Real runs print overall and current-note progress bars with an ETA. Stages include raw note import, analysis, summary LLM processing, action item extraction, local classification, note writing, and final write/log completion.
- **Title metadata**: Summary note frontmatter `title`, H1, and filename are written from the same note title, for example `Conversation Title - Summary.md`.
- **Classification**: Each conversation is classified with project, area, tags, note_type, permanent_candidate, sensitivity, and confidence.
- **Bidirectional linking**: The raw note frontmatter is updated with `status: processed`, `summary_note`, `processed_at`, and `sensitivity`. The summary note links back to the raw note.
- **Action items**: Action items extracted by the LLM are rendered as Markdown checkboxes in the summary note.

To backfill existing note titles and filenames from each note H1, use the helper:

```bash
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --dry-run
python scripts/backfill_note_titles.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries
```

By default it overwrites existing `title` values from the first body line/H1 and renames the Markdown file to the title, preserving spaces and only replacing filesystem-unsafe characters. Add `--no-rename` to update only frontmatter. Add `--preserve-existing` only when you want to fill missing titles while keeping existing titles unchanged. Skipped notes print `reason=...`; rename collisions print `file-skip-reason=rename-target-exists`.

To bulk edit frontmatter tags across notes, use:

```bash
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --add ai-chat-summary --dry-run
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --remove raw --rename ai-chat=ai-chat-summary
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --set ai-chat-summary --set knowledge
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --sanitize
python scripts/edit_note_tags.py /path/to/Obsidian/SecondBrain/30_Resources/AI_Chat_Summaries --translate-korean --config config.yaml --dry-run
```

The tag helper edits YAML frontmatter `tags`, normalizes leading `#`, preserves tag order, removes duplicates, and supports `--add`, `--remove`, `--rename OLD=NEW`, `--set`, `--sanitize`, `--translate-korean`, and `--dry-run`. Tags are stored as English lowercase Obsidian-safe values using ASCII letters, numbers, hyphens, underscores, and `/` for nested tags. `--translate-korean` uses the remote OpenAI-compatible LLM configured in `config.yaml` to convert Korean/non-English tags to English before saving. Notes with no tag change print `reason=no-change`.

### Scan for new exports

```bash
secondbrain scan
```

Checks `importer.imports_dir` for unrecognized or unimported export files.

---

## Project/Area Linking and Category Feedback

The classification workflow turns summary notes into Obsidian KG nodes by linking them to existing Project and Area notes. Project and Area are independent axes: a single note can belong to both an active Project and an ongoing Area at the same time. Raw chat notes keep their source links but are excluded from KG classification targets by default.

Classification axes are configured in `classification.axes`. Each axis defines where existing category notes live, which frontmatter link field to write, and which candidate/correction fields users edit during review. This keeps Project/Area as the initial two axes while allowing later axes such as topic, system, priority, or lifecycle.

```yaml
classification:
  axes:
    - key: "project"
      dirs: ["10_Projects"]
      target_dir: "10_Projects"
      link_field: "project_links"
      candidate_field: "candidate_project"
      corrected_field: "corrected_project"
    - key: "area"
      dirs: ["20_Areas"]
      target_dir: "20_Areas"
      link_field: "area_links"
      candidate_field: "candidate_area"
      corrected_field: "corrected_area"
```

Initial policy:

```text
The LLM prompt requires one classification result for every configured axis.
Each axis is evaluated independently, so Project and Area can both be assigned.

remote confidence >= 0.82 on every existing-domain axis and local gate says shallow/simple -> auto-link without Claude
simple / shallow / low-importance note     -> accept local classification without Claude
new domain proposal or policy judgment     -> escalate to Claude
mixed or incomplete important classification -> escalate to Claude
Claude high confidence existing domain     -> auto-link that axis
Claude high confidence new domain          -> create that domain note and link it immediately
Claude medium confidence new domain        -> write category candidate
missing/low-confidence axes after fallback -> keep linked high-confidence axes and mark missing axes in rationale
still no confident axis                    -> classification_status: needs_review
```

Claude API keys must be provided through environment variables, not committed config. Claude model and timeout settings stay in `config.yaml`.

```bash
export ANTHROPIC_API_KEY="..."
```

### Classify summary notes

```bash
secondbrain-agent classify-notes --limit 20 --dry-run
secondbrain-agent classify-notes --limit 20
```

`--dry-run` lists target notes and catalog size without calling any LLM. The real run uses the configured remote LLM as the primary classifier. Claude is used only when the local classification gate says deeper analysis, new-domain governance, or policy judgment is needed.

During a real run, `classify-notes` prints per-note and overall progress bars with an ETA. Stages include note loading, analysis, local LLM processing, escalation decision, Claude wait/response when needed, and final write/log completion.

When a note is linked, the agent updates frontmatter:

```yaml
project: secondbrain
area: Knowledge Management
project_links:
  - "[[10_Projects/secondbrain]]"
area_links:
  - "[[20_Areas/Knowledge Management]]"
classification_status: linked
classification_method: claude_escalated
classification_confidence: 0.91
classification_complexity: moderate
classification_importance: medium
classification_depth: moderate
classification_ambiguity: low
classification_escalate_to_claude: false
```

`classify-notes` also repairs stale scalar axis fields from existing link fields. For example, if an older note already has `area_links` but still says `area: unknown`, the command syncs `area` from the linked Area note even when the note is skipped for reclassification.

The command also backfills deterministic linker retrieval fields on older notes, including `linker_summary`, `key_claims`, `decisions`, `action_items`, `concepts`, `temporal_context`, and boolean decision/action flags. Already classified notes are not sent back through the local LLM just to fill newer judgment fields such as `classification_depth` or `linker_mode`.

### Review category candidates

Claude can propose new categories. High-confidence proposals that cover all configured axes are created and linked immediately. Medium-confidence proposals are written as pending candidate notes first:

```text
00_Inbox/Category_Candidates/
```

Generate a review dashboard:

```bash
secondbrain-agent review-categories
```

In Obsidian, approve/reject/correct a candidate by editing frontmatter:

Candidate notes use one field per configured classification axis:

```yaml
candidate_project: Remote LLM Infrastructure
candidate_area:
corrected_project:
corrected_area:
```

```yaml
decision: approve
```

```yaml
decision: reject
user_feedback: "별도 project가 아니라 secondbrain 구현 세부사항임."
```

```yaml
decision: correct
corrected_project: secondbrain
user_feedback: "secondbrain 하위 구현 주제로 분류."
```

Apply feedback:

```bash
secondbrain-agent apply-feedback --dry-run
secondbrain-agent apply-feedback
```

Feedback is recorded under `_Agent/Classification/feedback.jsonl` and included in later Claude classification context.

### Review classification policy

Claude can also review the policy itself using accumulated decisions and feedback:

```bash
secondbrain-agent review-policy
```

This writes a pending review note under:

```text
_Agent/Classification/Policy_Reviews/
```

After setting `policy_decision: approve` in the review note, apply it:

```bash
secondbrain-agent apply-policy
```

Approved policy updates are stored in `_Agent/Classification/policy.yaml`.

---

## Privacy and Needs\_Review Behavior

The agent includes a privacy filter that runs before any LLM call. Configure it in `config.yaml`:

```yaml
privacy:
  skip_if_sensitive: true
  needs_review_dir: "00_Inbox/AI_Chats/Needs_Review"
  sensitive_keywords:
    - "confidential"
    - "nda"
    - "internal only"
```

### What is detected automatically

- PEM private keys and certificates
- OpenAI `sk-...` and Anthropic API keys
- AWS `AKIA...` access key IDs
- Generic `key=`, `token=`, `secret=`, `password=` assignments
- Database connection strings (e.g. `postgres://user:pass@host`)
- Any keywords listed under `privacy.sensitive_keywords`

### Behavior when sensitivity is detected

| `skip_if_sensitive` | Result |
|---------------------|--------|
| `true` | Conversation is **not sent to the LLM**. A Needs_Review note is written to `needs_review_dir` with the reason and detected sensitivity. |
| `false` | Conversation is **masked** (secrets replaced with `[REDACTED]`) before being sent to the LLM, then processed normally. |

### Needs\_Review notes

Needs_Review notes are written to `obsidian.vault_path / privacy.needs_review_dir`. Each note includes:

- Source file and source ID
- Reason for routing to review (e.g. `api_key_detected`)
- Detected sensitivity details
- Recommended manual action

The raw note frontmatter is updated to `status: needs_review` with a link to the review note. Re-running `process` on an already-reviewed conversation is idempotent — the same review note is overwritten, not duplicated.

To act on Needs_Review notes, open them in Obsidian, review the content manually, and either delete the raw note or re-export with sensitive data removed before re-running `process`.

---

## Search and Synthesize

### Keyword search

Search the vault with a keyword query:

```bash
secondbrain search "python async patterns" --max-results 10
```

The search scans only directories listed under `search.allowed_dirs` in `config.yaml` and skips directories listed under `search.excluded_dirs` (e.g. Needs_Review, `.obsidian`). Results show the note title, relative path, a matching snippet, and a relevance score.

Configure which directories are searchable:

```yaml
search:
  allowed_dirs:
    - "00_Inbox"
    - "10_Projects"
    - "20_Areas"
    - "30_Resources"
    - "40_Permanent"
  excluded_dirs:
    - "00_Inbox/AI_Chats/Needs_Review"
    - "_Agent"
    - ".obsidian"
```

### LLM synthesis

Synthesize an answer grounded in your notes:

```bash
secondbrain synthesize "What have I learned about async Python?"
```

The command searches the vault, selects the top matching notes (up to `--max-sources`, default 5), and sends their content to the configured LLM to generate a grounded synthesis with cited Obsidian wikilinks.

Options:

| Flag | Description |
|------|-------------|
| `--max-sources N` | Maximum source notes to include (default: 5) |
| `--save` | Write the synthesis note to `synthesize.syntheses_dir` (default: `30_Resources/Syntheses`) |
| `--dry-run` | Show selected sources and planned output path without calling the LLM |

```bash
# Preview without writing or calling the LLM
secondbrain synthesize "async Python" --dry-run

# Save synthesis to vault
secondbrain synthesize "async Python" --save
```

---

## Permanent Note Candidates

When the LLM classifies a conversation as `permanent_candidate: true`, it is eligible for promotion to a permanent note candidate.

### Generate candidates

```bash
# Scan summary_notes_dir for eligible notes
secondbrain generate-candidate

# Use a specific summary note
secondbrain generate-candidate --source /path/to/summary_note.md

# Generate even if permanent_candidate is not set
secondbrain generate-candidate --source /path/to/note.md --force

# Preview without writing
secondbrain generate-candidate --dry-run
```

Candidate notes are written **only** to `permanent_candidates.candidates_dir` (default: `40_Permanent/Candidates`). They are never written directly to `40_Permanent`. Each candidate note includes:

- One-sentence thesis
- Core idea
- Supporting source wikilinks
- Open questions for further exploration
- Frontmatter: `type: permanent_candidate`, `status: candidate`

To promote a candidate to a permanent note, open it in Obsidian, refine it, and move it manually to `40_Permanent`.

---

## Agent Memory Files (MEMORY.md, USER.md, SKILLS.md)

The agent maintains three durable memory files under `agent.agent_dir` (default: `_Agent`) inside your vault:

| File | Purpose |
|------|---------|
| `MEMORY.md` | Durable, generalizable insights learned from conversations — things worth remembering across sessions |
| `USER.md` | Information about the vault owner's goals, preferences, and context |
| `SKILLS.md` | Documented repeatable workflows the agent can invoke by name |

These files are created automatically on first run. They are never auto-populated with raw conversation content — only explicit, high-quality entries are appended. Sensitive information is filtered before writing.

### Registered skills

`SKILLS.md` contains documented skill entries for:

- `summarize_ai_chat` — Generate a structured summary of an AI chat export
- `classify_conversation` — Classify a conversation by project, area, tags, note_type, and sensitivity
- `extract_action_items` — Extract actionable tasks from a conversation summary
- `create_permanent_candidate` — Generate a candidate permanent note from a high-value summary
- `search_secondbrain` — Keyword search the vault and optionally synthesize with LLM

Skills follow a structured format with `name`, `purpose`, `trigger`, `inputs`, `outputs`, and `procedure` fields, making them machine-readable for agent orchestration.

---

## Inspecting Logs and Reports

After each `process` run, a timestamped Markdown report is written to your agent logs directory (default: `<vault>/_Agent/logs/`):

```
_Agent/logs/report_20260601T120000_process.md
```

Each report includes:

- **Command** and **model/provider** used (no API keys stored)
- **Counts**: processed, skipped, failed, review-required
- **Output file paths** written during the run
- **Errors** for any failed conversations
- **Recommended next actions**

To change the logs directory, set `logs.logs_dir` in `config.yaml`:

```yaml
logs:
  logs_dir: "/absolute/path/to/logs"
```

---

## Recommended Ralph Loop Usage and Safety Checks

The Ralph agent runs one user story per iteration on the `ralph/secondbrain-agent-knowledge-layer` branch. Use it for autonomous feature implementation within a well-defined PRD.

### Starting a Ralph loop

```bash
# From the secondbrain repo root
claude --model claude-sonnet-4-6 < scripts/ralph/prompt.md
```

Or configure a recurring loop via Claude Code's `/loop` skill.

### Safety checks before each iteration

Before letting Ralph run, verify:

1. **Branch is correct**: Ralph must be on `ralph/secondbrain-agent-knowledge-layer`, not `main`.
2. **Tests are green**: Run `pytest` to confirm the baseline is clean.
3. **No untracked sensitive files**: Run `git status` and ensure no `.env` or secret files are staged.
4. **Review the PRD**: Confirm the next `passes: false` story is the one you want implemented.

### What Ralph will and will not do

| Ralph will | Ralph will not |
|------------|---------------|
| Implement one story per iteration | Modify `40_Permanent` notes directly |
| Run `pytest` before committing | Delete raw chat files |
| Update `prd.json` and `progress.txt` | Hardcode API keys |
| Write changes only to the project directory | Push to `main` |
| Add reusable patterns to `progress.txt` | Require a local LLM |

### After Ralph completes all stories

When all stories have `passes: true`, Ralph outputs `COMPLETE`. At that point:

1. Review the full diff with `git diff main..HEAD`
2. Run the full test suite: `pytest`
3. Open a pull request for human review before merging to `main`
4. Check `_Agent/logs/` for any processing reports or review-required notes

---

## Development

```bash
# Run all tests
pytest

# Run a specific test file
pytest tests/test_cli.py -v

# Install with dev dependencies
pip install -e ".[dev]"
```
# secondbrain
